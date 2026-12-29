// primitives/draft/mtp/mtp.hpp - Canonical header-only MTP / DMTP-5 & speculative verification primitive.
//
// Shared header-only helpers in namespace strata::primitives::mtp:
//   - Zero STL / heap dependencies (no <cstring>, <vector>, <string>, <algorithm>, malloc/new; uses __builtin_memcpy)
//   - Zero -fgpu-rdc requirement (all helpers __host__ __device__ __forceinline__ under CUDA/HIP)
//   - Compiles cleanly under plain host g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror and HIP/CUDA
//   - Captures every real cross-family diff in small POD structs (zero model-name branches):
//       1. Greedy chain & multi-branch tree verification (parent array, depth-ordered match, EOS/budget clamp)
//       2. Exact speculative rejection sampling (sparse p vs sparse q, point-mass rule when q missing,
//          residual norm(max(0, p - q)), inverse-CDF pick, zero-mass & NaN/Inf guards)
//       3. Per-call gated proposal row classification (MuOffer / PointOffer / NullTail / PlainBonus) and
//          unrenormalized masked measure mu(id) retention checks
//       4. Coupled-draft Philox counter arithmetic & penalty ring window indexing
//       5. Speculative cost-ratio / expected-tokens math (geometric & heterogeneous chains, renewal-reward
//          gate including already-spent draft time, piecewise linear cost interpolation, draft-head row cap)
//       6. Closed-loop adaptive MTP controller (8-bin empirical calibration, fast/slow accept EMAs, hysteresis cap)
//       7. Proxy-head calibrated top-1 softmax correction (replacing proxy exponentials with exact exponentials)
#pragma once

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__forceinline__)
#define STRATA_MTP_HD __host__ __device__ __forceinline__
#define STRATA_MTP_D  __device__ __forceinline__
#else
#define STRATA_MTP_HD __host__ __device__ __attribute__((always_inline)) inline
#define STRATA_MTP_D  __device__ __attribute__((always_inline)) inline
#endif
#else
#define STRATA_MTP_HD inline
#define STRATA_MTP_D  inline
#endif

namespace strata::primitives::mtp {

static constexpr int kMaxSpecEntries = 64;
static constexpr int kSpecQStride = 2 * kMaxSpecEntries;
static constexpr int kMaxTreeNodes = 32;
static constexpr int kMaxCostT = 16;
static constexpr int kCalibBins = 8;
static constexpr int kLookupBuckets = 4;
static constexpr int32_t kInvalidToken = -1;
static constexpr int32_t kProposalErrorToken = -2147483647;
static constexpr uint64_t kCtrDraft = (1ull << 61);
static constexpr uint64_t kCtrAccept = (1ull << 62);
static constexpr uint64_t kCtrResid = (1ull << 63);

enum class ProposalRowKind : uint8_t {
    MuOffer = 0,
    PointOffer = 1,
    NullTail = 2,
    PlainBonus = 3,
};

enum class VerifyAcceptMode : uint8_t {
    GreedyExact = 0,          // Accept iff target_next[node] == child_tok
    RejectionStrictLess = 1,  // Accept iff p(d) > 0 && u * q(d) < p(d) (missing q = point mass)
    RejectionLessOrEqual = 2, // Accept iff p(d) > 0 && u * q(d) <= p(d)
};

struct SpecPView {
    const int32_t* ids = nullptr;
    const double* probs = nullptr;
    int n = 0;
};

struct SpecQView {
    const int32_t* ids = nullptr;
    const float* probs = nullptr;
    int n = -1; // n < 0 means no q list (point mass at draft token d, never q = 0)
};

struct SpecVerifyResult {
    int32_t token = kInvalidToken;
    int accepted = 0; // 1 = draft kept, 0 = rejected / residual sampled
    int error = 0;    // 1 = invalid proposal/measure/zero-residual error token emitted
};

struct TreeVerifyResult {
    int accepted_drafts = 0; // Number of matched draft edges along path (0..depth)
    int path_nodes = 1;      // Number of accepted nodes including root anchor (1 + accepted_drafts)
    int32_t bonus_token = kInvalidToken;
    int32_t last_node = 0;
    int hit_eos = 0;
};

struct SpecCostConfig {
    int max_t = 8;
    double margin = 0.03;
    double extra_use_cost = 0.0;
    double dense_ms = 1.0;
    double cpu_all_miss_ms = 0.0;
    double hit_rate = 1.0;
    double sync_ms = 0.0;
    double mtp_draft_ms = 0.25;
    double lookup_draft_ms = 0.02;
    double rho0 = 0.29;
    float dcut = 0.35f;
};

struct AdaptiveMtpConfig {
    int enabled = 1;
    int base_t = 5;
    int min_t = 4;
    int max_t = 7;
    float base_min_p = 0.40f;
    float floor_min_p = 0.14f;
    float ceil_min_p = 0.36f;
    float step0_gate = 0.15f;
    float survival_gate = 0.22f;
    float fast_ema_decay = 0.80f;
    float slow_ema_decay = 0.95f;
    float bin_ema_decay = 0.96f;
};

struct AdaptiveMtpState {
    int cur_t_cap = 5;
    float cur_min_p = 0.25f;
    float ema_fast = 0.66f;
    float ema_slow = 0.66f;
    int up_streak = 0;
    int down_streak = 0;
    float bin_acc_ema[kCalibBins];
};

struct GatedMeasureMeta {
    int t_rows = 1;
    int n_q = 0;
    int offers = 0;
    int attempts = 0;
    int failed_index = -1;
    bool from_suffix = false;
    bool null_tail = false;
};

// ---------------------------------------------------------------------------
// Portable scalar / bitwise helpers (zero STL, strict -Wpedantic safe)
// ---------------------------------------------------------------------------

STRATA_MTP_HD uint32_t f32_to_bits(float x) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &x, sizeof(uint32_t));
    return u;
}

STRATA_MTP_HD float bits_to_f32(uint32_t u) {
    float x = 0.0f;
    __builtin_memcpy(&x, &u, sizeof(float));
    return x;
}

STRATA_MTP_HD uint64_t f64_to_bits(double x) {
    uint64_t u = 0ull;
    __builtin_memcpy(&u, &x, sizeof(uint64_t));
    return u;
}

STRATA_MTP_HD bool f32_isfinite_bits(float x) {
    return (f32_to_bits(x) & 0x7F800000u) != 0x7F800000u;
}

STRATA_MTP_HD bool f64_isfinite_bits(double x) {
    return (f64_to_bits(x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

STRATA_MTP_HD int clamp_i32(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

STRATA_MTP_HD float clamp_f32(float v, float lo, float hi) {
    if (!f32_isfinite_bits(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

STRATA_MTP_HD double clamp_prob_f64(double p) {
    if (!f64_isfinite_bits(p) || !(p > 0.0)) return 0.0;
    if (p >= 1.0) return 1.0;
    return p;
}

STRATA_MTP_HD int64_t max_i64(int64_t a, int64_t b) {
    return (a >= b) ? a : b;
}

// ---------------------------------------------------------------------------
// Coupled-draft counter arithmetic, row classification, and head-row cap
// ---------------------------------------------------------------------------

STRATA_MTP_HD ProposalRowKind classify_proposal_row(int t, int T, int n_q) {
    if (t == T - 1) {
        return (n_q == T) ? ProposalRowKind::NullTail : ProposalRowKind::PlainBonus;
    }
    return (t < n_q) ? ProposalRowKind::MuOffer : ProposalRowKind::PointOffer;
}

STRATA_MTP_HD int64_t coupled_draft_cell(int64_t p, int accepted, int step_j) {
    return p + accepted + step_j;
}

STRATA_MTP_HD uint64_t coupled_draft_counter(int64_t cell) {
    return static_cast<uint64_t>(cell + 1);
}

STRATA_MTP_HD int coupled_hist_len(int penalty_last_n, int cap) {
    if (penalty_last_n <= 0 || cap <= 0) return 0;
    return (penalty_last_n < cap) ? penalty_last_n : cap;
}

STRATA_MTP_HD int coupled_hist_start(int cap, int step_j, int hist_len) {
    return cap + step_j - hist_len;
}

STRATA_MTP_HD int64_t mtp_draft_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) {
    const int64_t q4_row = (q4_head && n_embd > 0 && (n_embd % 32) == 0) ? ((n_embd / 32) * 18) : 0;
    return max_i64(head_row_bytes, q4_row);
}

// Unpacks float probability stored as raw int32 bits in a packed q row [ids(64), prob_bits(64)].
STRATA_MTP_HD float packed_q_prob(const int32_t* q_row, int entry) {
    if (q_row == nullptr || entry < 0 || entry >= kMaxSpecEntries) return 0.0f;
    return bits_to_f32(static_cast<uint32_t>(q_row[kMaxSpecEntries + entry]));
}

STRATA_MTP_HD float packed_q_mass_at(const int32_t* q_row, int32_t token_id) {
    if (q_row == nullptr || token_id < 0) return 0.0f;
    for (int i = 0; i < kMaxSpecEntries && q_row[i] >= 0; ++i) {
        if (q_row[i] == token_id) return packed_q_prob(q_row, i);
    }
    return 0.0f;
}

// Masks raw q row into immutable unrenormalized measure mu:
// retains float bits for entries with (q >= theta || id == rescue_id), writes +0.0f otherwise.
STRATA_MTP_HD bool mask_proposal_measure_row(
    const int32_t* raw_row, int32_t* masked_row, float theta, int32_t rescue_id, int32_t vocab_size
) {
    if (raw_row == nullptr || masked_row == nullptr || !f32_isfinite_bits(theta) || theta < 0.0f || vocab_size <= 0) {
        return false;
    }
    __builtin_memcpy(masked_row, raw_row, sizeof(int32_t) * kSpecQStride);
    int n = 0;
    for (; n < kMaxSpecEntries && raw_row[n] >= 0; ++n) {
        const int32_t tid = raw_row[n];
        const float q = packed_q_prob(raw_row, n);
        if (tid >= vocab_size || !f32_isfinite_bits(q) || q < 0.0f || q > 1.0f) return false;
        for (int j = 0; j < n; ++j) {
            if (raw_row[j] == tid) return false;
        }
        if (!(q >= theta || tid == rescue_id)) {
            const uint32_t zero_bits = 0u;
            __builtin_memcpy(masked_row + kMaxSpecEntries + n, &zero_bits, sizeof(uint32_t));
        }
    }
    return n > 0;
}

// ---------------------------------------------------------------------------
// Exact speculative rejection sampling (greedy, sampled, point-mass, mu/null)
// ---------------------------------------------------------------------------

// Inverse-CDF selection over unnormalized nonnegative weights w[0..n-1] with total `sum`.
STRATA_MTP_HD int32_t spec_pick_weighted(const SpecPView& P, const double* w, double sum, float u) {
    if (P.ids == nullptr || P.n <= 0 || !(sum > 0.0) || !f64_isfinite_bits(sum)) {
        return kInvalidToken;
    }
    const double u_d = clamp_prob_f64(static_cast<double>(u));
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < P.n; ++i) {
        const double wi = w[i];
        if (!f64_isfinite_bits(wi) || !(wi > 0.0)) continue;
        last = i;
        cum += wi / sum;
        if (u_d < cum) return P.ids[i];
    }
    return (last >= 0) ? P.ids[last] : P.ids[P.n - 1];
}

// Plain inverse-CDF sample from normalized distribution P.
STRATA_MTP_HD int32_t spec_sample_plain(const SpecPView& P, float u_pick) {
    if (P.ids == nullptr || P.probs == nullptr || P.n <= 0) return kInvalidToken;
    double sum = 0.0;
    for (int i = 0; i < P.n; ++i) {
        const double pi = P.probs[i];
        if (f64_isfinite_bits(pi) && pi > 0.0) sum += pi;
    }
    if (!(sum > 0.0)) return kInvalidToken;
    return spec_pick_weighted(P, P.probs, sum, u_pick);
}

// Helper: looks up nonnegative finite mass for token_id in sparse P or Q.
STRATA_MTP_HD double lookup_p_mass(const SpecPView& P, int32_t token_id) {
    if (P.ids == nullptr || P.probs == nullptr || P.n <= 0) return 0.0;
    for (int i = 0; i < P.n; ++i) {
        if (P.ids[i] == token_id) {
            const double v = P.probs[i];
            return (f64_isfinite_bits(v) && v > 0.0) ? v : 0.0;
        }
    }
    return 0.0;
}

STRATA_MTP_HD double lookup_q_mass(const SpecQView& Q, int32_t token_id, bool& found) {
    found = false;
    if (Q.n < 0 || Q.ids == nullptr || Q.probs == nullptr) return -1.0;
    for (int i = 0; i < Q.n; ++i) {
        if (Q.ids[i] == token_id) {
            found = true;
            const double v = static_cast<double>(Q.probs[i]);
            return f64_isfinite_bits(v) ? v : -1.0;
        }
    }
    return -1.0;
}

// Evaluates one speculative verification row against target distribution P and draft law Q:
//   - Missing Q (Q.n < 0) or draft absent from Q => point mass at d (accept prob p(d), residual p \ {d}).
//   - Present finite q(d) > 0 => accept iff u_accept * q(d) < p(d) (or <= under RejectionLessOrEqual);
//     on reject, sample from residual norm(max(0, p - q)).
//   - If residual mass is 0 due to rounding (p == q everywhere), keeps {d, 1}.
//   - Caller supplies residual scratch w_buf[min(P.n, kMaxSpecEntries)] (zero stack bloat on GPU).
STRATA_MTP_HD SpecVerifyResult spec_verify_row_exact(
    const SpecPView& P,
    int32_t draft_tok,
    const SpecQView& Q,
    float u_accept,
    float u_resid,
    VerifyAcceptMode mode,
    double* w_buf
) {
    SpecVerifyResult res{};
    if (P.ids == nullptr || P.probs == nullptr || P.n <= 0 || w_buf == nullptr) {
        res.token = kProposalErrorToken;
        res.error = 1;
        return res;
    }
    const int n = (P.n < kMaxSpecEntries) ? P.n : kMaxSpecEntries;
    const SpecPView P_clamped{P.ids, P.probs, n};
    const double pd = lookup_p_mass(P_clamped, draft_tok);

    if (mode == VerifyAcceptMode::GreedyExact) {
        int best_i = -1;
        double best_p = -1.0;
        for (int i = 0; i < n; ++i) {
            const double pi = P.probs[i];
            if (!f64_isfinite_bits(pi)) continue;
            if (pi > best_p || (pi == best_p && (best_i < 0 || P.ids[i] < P.ids[best_i]))) {
                best_p = pi;
                best_i = i;
            }
        }
        if (best_i < 0 || !(best_p > 0.0)) {
            res.token = kProposalErrorToken;
            res.error = 1;
            return res;
        }
        res.token = P.ids[best_i];
        res.accepted = (res.token == draft_tok) ? 1 : 0;
        return res;
    }

    bool q_found = false;
    const double qd = lookup_q_mass(Q, draft_tok, q_found);
    const bool point = (!q_found) || !(qd > 0.0);
    const double ua = clamp_prob_f64(static_cast<double>(u_accept));

    bool accept = false;
    if (pd > 0.0) {
        if (point) {
            accept = (mode == VerifyAcceptMode::RejectionLessOrEqual) ? (ua <= pd) : (ua < pd);
        } else {
            const double lhs = ua * qd;
            accept = (mode == VerifyAcceptMode::RejectionLessOrEqual) ? (lhs <= pd) : (lhs < pd);
        }
    }
    if (accept) {
        res.token = draft_tok;
        res.accepted = 1;
        return res;
    }

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double pi = P.probs[i];
        const double p_safe = (f64_isfinite_bits(pi) && pi > 0.0) ? pi : 0.0;
        double wi = 0.0;
        if (point) {
            wi = (P.ids[i] == draft_tok) ? 0.0 : p_safe;
        } else {
            bool dummy = false;
            const double qi_raw = lookup_q_mass(Q, P.ids[i], dummy);
            const double qi = (dummy && qi_raw > 0.0) ? qi_raw : 0.0;
            wi = p_safe - qi;
            if (wi < 0.0) wi = 0.0;
        }
        w_buf[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0) || !f64_isfinite_bits(sum)) {
        // Rounding-exact agreement between p and q: keep draft if it has positive target support.
        if (pd > 0.0) {
            res.token = draft_tok;
            res.accepted = 1;
            return res;
        }
        res.token = kProposalErrorToken;
        res.error = 1;
        return res;
    }
    res.token = spec_pick_weighted(P_clamped, w_buf, sum, u_resid);
    res.accepted = 0;
    return res;
}

// Evaluates a MuOffer or NullTail row under an unrenormalized masked measure mu.
// Missing/nonpositive/nonfinite mu(d) (MuOffer) or zero residual mass (NullTail) returns kProposalErrorToken.
STRATA_MTP_HD SpecVerifyResult spec_verify_gated_row(
    ProposalRowKind kind,
    const SpecPView& P,
    int32_t draft_tok,
    const SpecQView& mu,
    float u_accept,
    float u_resid,
    double* w_buf
) {
    SpecVerifyResult res{};
    if (P.ids == nullptr || P.probs == nullptr || P.n <= 0 || w_buf == nullptr) {
        res.token = kProposalErrorToken;
        res.error = 1;
        return res;
    }
    if (kind == ProposalRowKind::PlainBonus) {
        res.token = spec_sample_plain(P, u_resid);
        res.accepted = 0;
        res.error = (res.token < 0) ? 1 : 0;
        if (res.error) res.token = kProposalErrorToken;
        return res;
    }
    if (kind == ProposalRowKind::PointOffer) {
        const SpecQView no_q{nullptr, nullptr, -1};
        return spec_verify_row_exact(P, draft_tok, no_q, u_accept, u_resid, VerifyAcceptMode::RejectionStrictLess, w_buf);
    }

    const int n = (P.n < kMaxSpecEntries) ? P.n : kMaxSpecEntries;
    const SpecPView P_clamped{P.ids, P.probs, n};

    if (kind == ProposalRowKind::MuOffer) {
        bool found = false;
        const double mu_d = lookup_q_mass(mu, draft_tok, found);
        if (!found || !f64_isfinite_bits(mu_d) || !(mu_d > 0.0)) {
            res.token = kProposalErrorToken;
            res.error = 1;
            return res;
        }
        const double pd = lookup_p_mass(P_clamped, draft_tok);
        const double ua = clamp_prob_f64(static_cast<double>(u_accept));
        if (pd > 0.0 && ua * mu_d < pd) {
            res.token = draft_tok;
            res.accepted = 1;
            return res;
        }
    }

    // Residual (p - mu)+ for both rejected MuOffer and NullTail.
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double pi = P.probs[i];
        const double p_safe = (f64_isfinite_bits(pi) && pi > 0.0) ? pi : 0.0;
        bool found = false;
        const double mi_raw = lookup_q_mass(mu, P.ids[i], found);
        if (found && !f64_isfinite_bits(mi_raw)) {
            res.token = kProposalErrorToken;
            res.error = 1;
            return res;
        }
        const double mi = (found && mi_raw > 0.0) ? mi_raw : 0.0;
        const double wi = (p_safe > mi) ? (p_safe - mi) : 0.0;
        w_buf[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0) || !f64_isfinite_bits(sum)) {
        res.token = kProposalErrorToken;
        res.error = 1;
        return res;
    }
    res.token = spec_pick_weighted(P_clamped, w_buf, sum, u_resid);
    res.accepted = 0;
    return res;
}

// ---------------------------------------------------------------------------
// Greedy chain & multi-branch tree verification (exact lossless prefix walk)
// ---------------------------------------------------------------------------

// Linear chain verify: draft_toks[0..n_draft-1], target_next[0..n_draft].
// Stops on first mismatch, on EOS (never feeds EOS), or at emit_budget - 1 accepted drafts.
STRATA_MTP_HD TreeVerifyResult verify_greedy_chain(
    const int32_t* draft_toks,
    const int32_t* target_next,
    int n_draft,
    int emit_budget,
    int32_t eos_tok
) {
    TreeVerifyResult out{};
    const int max_acc = (emit_budget > 0 && emit_budget - 1 < n_draft) ? (emit_budget - 1) : n_draft;
    int a = 0;
    while (a < max_acc && target_next[a] == draft_toks[a]) {
        if (eos_tok >= 0 && draft_toks[a] == eos_tok) {
            out.hit_eos = 1;
            break;
        }
        ++a;
    }
    out.accepted_drafts = a;
    out.path_nodes = a + 1;
    out.last_node = a;
    out.bonus_token = target_next[a];
    if (eos_tok >= 0 && out.bonus_token == eos_tok) {
        out.hit_eos = 1;
    }
    return out;
}

// Exact greedy walk down a parent-indexed speculative tree (root = 0, parent[0] = -1).
// Writes accepted node indices into out_path[0..path_nodes-1] and emitted tokens into out_emitted[0..path_nodes-1].
// Matches the lowest-index child j > cur whose parent[j] == cur && tree_toks[j] == target_next[cur].
STRATA_MTP_HD TreeVerifyResult verify_greedy_tree(
    const int32_t* tree_toks,
    const int8_t* tree_parents,
    int n_nodes,
    const int32_t* target_next,
    int emit_budget,
    int32_t eos_tok,
    int32_t* out_path,
    int32_t* out_emitted
) {
    TreeVerifyResult out{};
    if (n_nodes <= 0 || tree_toks == nullptr || tree_parents == nullptr || target_next == nullptr) {
        return out;
    }
    int cur_node = 0;
    int n_path = 0;
    while (true) {
        if (out_path != nullptr) out_path[n_path] = cur_node;
        const int32_t tok_next = target_next[cur_node];
        if (out_emitted != nullptr) out_emitted[n_path] = tok_next;
        ++n_path;

        if (eos_tok >= 0 && tok_next == eos_tok) {
            out.hit_eos = 1;
            break;
        }
        if (emit_budget > 0 && n_path >= emit_budget) {
            break;
        }
        int next_child = -1;
        for (int j = cur_node + 1; j < n_nodes; ++j) {
            if (static_cast<int>(tree_parents[j]) == cur_node && tree_toks[j] == tok_next) {
                next_child = j;
                break;
            }
        }
        if (next_child < 0) break;
        cur_node = next_child;
    }
    out.path_nodes = n_path;
    out.accepted_drafts = n_path - 1;
    out.last_node = cur_node;
    out.bonus_token = target_next[cur_node];
    return out;
}

// ---------------------------------------------------------------------------
// Expected tokens, speculative cost ratios, and renewal-reward gating
// ---------------------------------------------------------------------------

// Expected committed tokens per verify window: 1 + sum_{i=0..k-1} prod_{j<=i} p_j.
STRATA_MTP_HD double expected_tokens_chain(const double* probs, int k, bool same_prob) {
    if (k <= 0 || probs == nullptr) return 1.0;
    double e = 1.0;
    double run = 1.0;
    for (int i = 0; i < k; ++i) {
        const double p = clamp_prob_f64(same_prob ? probs[0] : probs[i]);
        run *= p;
        e += run;
    }
    return e;
}

STRATA_MTP_HD double spec_cost_ratio(double expected_toks, double verify_ms, double draft_ms) {
    const double denom = verify_ms + draft_ms;
    if (!(denom > 0.0) || !f64_isfinite_bits(denom) || !f64_isfinite_bits(expected_toks)) {
        return 0.0;
    }
    return expected_toks / denom;
}

// Picks draft depth k in [0, avail] maximizing E(k) / (cost_ms[k] + extra_ms).
// cost_ms[t-1] gives the round time for a verify window of t = k + 1 rows (t = 1..max_t).
// Returns 0 if no speculative width beats plain_rate * (1 + margin).
STRATA_MTP_HD int choose_best_spec_k(
    const double* probs,
    bool same_prob,
    int avail,
    const double* cost_ms_by_t,
    int max_t,
    double extra_draft_ms,
    double margin,
    double& out_best_rate
) {
    out_best_rate = 0.0;
    if (cost_ms_by_t == nullptr || max_t < 1 || !(cost_ms_by_t[0] > 0.0)) return 0;
    const double plain_rate = 1.0 / cost_ms_by_t[0];
    out_best_rate = plain_rate;
    const int k_max = clamp_i32(avail, 0, max_t - 1);
    if (k_max <= 0 || probs == nullptr) return 0;

    double e = 1.0;
    double run = 1.0;
    double best_r = 0.0;
    int best_k = 0;
    for (int k = 1; k <= k_max; ++k) {
        const double p = clamp_prob_f64(same_prob ? probs[0] : probs[k - 1]);
        run *= p;
        e += run;
        const double r = spec_cost_ratio(e, cost_ms_by_t[k], extra_draft_ms);
        if (r > best_r) {
            best_r = r;
            best_k = k;
        }
    }
    if (best_k > 0 && best_r > plain_rate * (1.0 + margin)) {
        out_best_rate = best_r;
        return best_k;
    }
    return 0;
}

// Renewal-reward continuation gate including already-spent draft time in both denominators:
// returns true iff extending from depth d to d+1 with marginal acceptance q_next increases tok/ms.
STRATA_MTP_HD bool renewal_reward_continue(
    double e_cur,
    double run_cur,
    double q_next,
    double cost_cur_ms,
    double cost_next_ms,
    double spent_ms,
    double step_ms,
    bool probe_unmeasured
) {
    const double r_cur = spec_cost_ratio(e_cur, cost_cur_ms, spent_ms);
    const double q = clamp_prob_f64(q_next);
    const double r_next = spec_cost_ratio(e_cur + run_cur * q, cost_next_ms, spent_ms + step_ms);
    return (r_next > r_cur) || probe_unmeasured;
}

// Analytical step cost model (dense + distinct-expert CPU miss scaling + sync + draft).
STRATA_MTP_HD double analytical_step_ms(
    const SpecCostConfig& cfg, double dense_ratio, double distinct_ratio, int k, bool is_mtp
) {
    const int n = clamp_i32(k + 1, 1, kMaxCostT);
    const double u = (distinct_ratio > 0.0) ? distinct_ratio : 1.0;
    const double uses_per_expert = static_cast<double>(n) / u;
    const double cpu = (1.0 - cfg.hit_rate) * cfg.cpu_all_miss_ms * u *
                       (1.0 + cfg.extra_use_cost * (uses_per_expert - 1.0));
    const double draft = static_cast<double>(k) * (is_mtp ? cfg.mtp_draft_ms : cfg.lookup_draft_ms);
    return cfg.dense_ms * dense_ratio + cpu + cfg.sync_ms + draft;
}

// Calibrated proxy-head top-1 probability: replaces candidate proxy exp terms with exact exp terms.
STRATA_MTP_HD float proxy_calibrated_top1_prob(
    float z_tiles, const float* proxy_logits, const float* exact_logits, int n_cand, float best_exact
) {
    if (!f32_isfinite_bits(best_exact) || !f32_isfinite_bits(z_tiles)) return 0.0f;
    float z_tot = z_tiles;
    for (int c = 0; c < n_cand; ++c) {
        const float ex = exact_logits[c];
        const float px = proxy_logits[c];
        if (f32_isfinite_bits(ex)) z_tot += expf(ex - best_exact);
        if (f32_isfinite_bits(px)) z_tot -= expf(px - best_exact);
    }
    if (!f32_isfinite_bits(z_tot)) return 0.0f;
    return 1.0f / ((z_tot > 1.0f) ? z_tot : 1.0f);
}

// ---------------------------------------------------------------------------
// Closed-loop adaptive MTP controller (8-bin calibration + hysteresis cap)
// ---------------------------------------------------------------------------

STRATA_MTP_HD int mtp_prob_bin8(float p) {
    if (!f32_isfinite_bits(p) || p < 0.10f) return 0;
    if (p < 0.15f) return 1;
    if (p < 0.20f) return 2;
    if (p < 0.25f) return 3;
    if (p < 0.32f) return 4;
    if (p < 0.42f) return 5;
    if (p < 0.60f) return 6;
    return 7;
}

STRATA_MTP_HD void adaptive_mtp_init(AdaptiveMtpState& st, const AdaptiveMtpConfig& cfg) {
    const float priors[kCalibBins] = {0.12f, 0.22f, 0.34f, 0.45f, 0.56f, 0.68f, 0.78f, 0.90f};
    for (int b = 0; b < kCalibBins; ++b) st.bin_acc_ema[b] = priors[b];
    st.cur_t_cap = clamp_i32(cfg.base_t, 2, cfg.max_t);
    st.cur_min_p = (cfg.base_min_p < 0.25f) ? cfg.base_min_p : 0.25f;
    st.ema_fast = 0.66f;
    st.ema_slow = 0.66f;
    st.up_streak = 0;
    st.down_streak = 0;
}

STRATA_MTP_HD int adaptive_mtp_select_prefix(
    const AdaptiveMtpState& st, const AdaptiveMtpConfig& cfg, const float* dprob, int n_avail
) {
    const int cap = (cfg.enabled != 0) ? st.cur_t_cap : cfg.base_t;
    const int max_drafts = (n_avail < cap - 1) ? n_avail : (cap - 1);
    if (max_drafts <= 0 || dprob == nullptr) return 0;

    if (cfg.enabled == 0) {
        int k = 0;
        while (k < max_drafts && f32_isfinite_bits(dprob[k]) && dprob[k] >= cfg.base_min_p) ++k;
        return (k == 0 && f32_isfinite_bits(dprob[0]) && dprob[0] >= cfg.step0_gate) ? 1 : k;
    }

    int k = 0;
    float cum_survival = 1.0f;
    for (; k < max_drafts; ++k) {
        const float raw_p = f32_isfinite_bits(dprob[k]) ? clamp_f32(dprob[k], 0.0f, 1.0f) : 0.0f;
        const float cal_p = st.bin_acc_ema[mtp_prob_bin8(raw_p)];
        const float eff_p = (raw_p >= cal_p) ? raw_p : cal_p;
        const float gate = (k == 0) ? cfg.step0_gate : st.cur_min_p;
        if (eff_p < gate && (cum_survival * eff_p) < cfg.survival_gate) break;
        cum_survival *= eff_p;
    }
    return k;
}

STRATA_MTP_HD void adaptive_mtp_update(
    AdaptiveMtpState& st, const AdaptiveMtpConfig& cfg, int n_proposed, int n_accepted, const float* dprob
) {
    if (cfg.enabled == 0 || n_proposed <= 0) return;
    const int acc_c = clamp_i32(n_accepted, 0, n_proposed);
    const float rate = static_cast<float>(acc_c) / static_cast<float>(n_proposed);
    st.ema_fast = cfg.fast_ema_decay * st.ema_fast + (1.0f - cfg.fast_ema_decay) * rate;
    st.ema_slow = cfg.slow_ema_decay * st.ema_slow + (1.0f - cfg.slow_ema_decay) * rate;

    if (dprob != nullptr) {
        const int n_tested = (n_proposed < acc_c + 1) ? n_proposed : (acc_c + 1);
        for (int i = 0; i < n_tested; ++i) {
            const int b = mtp_prob_bin8(dprob[i]);
            const float hit = (i < acc_c) ? 1.0f : 0.0f;
            st.bin_acc_ema[b] = cfg.bin_ema_decay * st.bin_acc_ema[b] + (1.0f - cfg.bin_ema_decay) * hit;
        }
    }

    if (st.ema_fast >= 0.68f) {
        st.cur_min_p = clamp_f32(st.cur_min_p - 0.02f, cfg.floor_min_p, cfg.ceil_min_p);
    } else if (st.ema_fast < 0.45f) {
        st.cur_min_p = clamp_f32(st.cur_min_p + 0.03f, cfg.floor_min_p, cfg.ceil_min_p);
    }

    if (st.ema_fast >= 0.70f && acc_c >= st.cur_t_cap - 2) {
        ++st.up_streak;
        st.down_streak = 0;
        if (st.up_streak >= 2 && st.cur_t_cap < cfg.max_t) {
            ++st.cur_t_cap;
            st.up_streak = 0;
        }
    } else if (st.ema_fast < 0.42f && acc_c <= 1) {
        ++st.down_streak;
        st.up_streak = 0;
        if (st.down_streak >= 3 && st.cur_t_cap > cfg.min_t) {
            --st.cur_t_cap;
            st.down_streak = 0;
        }
    } else {
        st.up_streak = 0;
        st.down_streak = 0;
    }
}

} // namespace strata::primitives::mtp
