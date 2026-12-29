// primitives/draft/dflash2/dflash2.hpp - Canonical header-only DFlash2 block-diffusion drafter primitive.
// Zero STL / heap (uses __builtin_memcpy); zero -fgpu-rdc; compiles cleanly under host C++20 and HIP/CUDA.
// Captures cross-family diffs via POD configs (no model-name branches):
//   - block_rows (8/16), top_k (16), rank (256), sliding_window (2048), optional tanh logit_softcap
//   - SelectorNormMode: TopKOnly, TopKOnlyZeroFloor (max(z, 1e-12f)), TopKPlusTail (full-vocab tail LSE)
//   - Deterministic top-K tie-break (strict >, lowest token id; NaN always loses), bounds-safe idx_map remap
//   - Window rules (spec_min_p, draft_conf, pcum decile survival, lookup-skip), adaptive EMA pause/probe,
//     and hardware cap / residency-budget helpers
#pragma once

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__forceinline__)
#define STRATA_DF2_HD __host__ __device__ __forceinline__
#define STRATA_DF2_D  __device__ __forceinline__
#else
#define STRATA_DF2_HD __host__ __device__ __attribute__((always_inline)) inline
#define STRATA_DF2_D  __device__ __attribute__((always_inline)) inline
#endif
#else
#define STRATA_DF2_HD inline
#define STRATA_DF2_D  inline
#endif

namespace strata::primitives::dflash2 {

static constexpr int kMaxTopK = 32;
static constexpr int kMaxBlockRows = 32;
static constexpr int kMaxRank = 512;
static constexpr int kPcumBins = 10;
static constexpr int32_t kInvalidToken = -1;
static constexpr int32_t kMaxTokenId = 0x7FFFFFFF;
static constexpr float kNegInf = -__builtin_huge_valf();
static constexpr float kProbFloorEps = 1e-12f;
static constexpr double kDefaultTierCutLimit = 0.10;
static constexpr int kDefaultPlainCtxHybrid = 2048;
static constexpr int kDefaultPlainCtxSlowArch = 3072;
static constexpr int kDefaultSlowArchBelowCc = 80;
static constexpr uint64_t kBigCardBytes = 48000000000ull;
static constexpr uint64_t kDesktopW8CardBytes = 15000000000ull;
static constexpr uint64_t kSmallCardMaxBytes = (13ull << 30);

enum class SelectorNormMode : uint8_t {
    TopKOnly = 0,          // Softmax over finite top-K candidates only; 0 if z <= 0 or non-finite
    TopKOnlyZeroFloor = 1, // Softmax over top-K with exp(s - smax) / max(z, 1e-12f)
    TopKPlusTail = 2,      // Softmax over softcapped top-K plus full-vocab tail (m_tail, l_tail)
};

enum class AcceptCompare : uint8_t {
    StrictLess = 0,  // u * q < p
    LessOrEqual = 1, // u * q <= p
};

struct DraftCand {
    float score = kNegInf;
    int32_t id = kInvalidToken;
};

struct DFlash2Config {
    int block_rows = 8;          // 1 anchor + (block_rows - 1) mask rows
    int top_k = 16;              // Candidate count per draft position
    int rank = 256;              // Bilinear selector codebook rank
    int vocab_size = 0;          // Full target vocabulary size (0 disables upper-bound check)
    int sliding_window = 2048;   // Drafter context attention window
    float logit_softcap = 0.0f;  // 0 disables tanh softcapping
    float norm_eps = 1e-6f;      // RMSNorm epsilon
    bool vocab_remapped = false; // Whether top-K indices pass through an idx_map subset table
    bool sanitize_nonfinite = true;
    SelectorNormMode norm_mode = SelectorNormMode::TopKOnly;
};

struct WindowRuleConfig {
    bool use_mtp = false;
    bool draft_on = true;
    bool df2_active = true;
    bool spec_cost = false;
    bool first_window = false;
    int chain_rows = 1;
    int cap = 8;
    int start = 8;
    double spec_min_p = 0.0;
    double draft_conf = 0.0;
    int kept_rows = 0;
    int lookup_skip_min_match = 0;
};

struct PcumConfig {
    float s1 = 0.40f;            // Survival floor for shallow drafts (1..2)
    float s2 = 0.57f;            // Survival floor for deeper drafts (3+)
    float alpha = 1.0f / 64.0f;  // Online per-decile EMA update weight
    float min_p = 0.0f;          // Per-draft raw probability floor
};

struct PcumState {
    float survival[kPcumBins];
    double prod = 1.0;
    int kept_rows = 0;
};

struct AdaptivePauseConfig {
    int enabled = 1;
    double min_acc = 3.0;
    double ema_alpha = 0.1;
    double resume_bonus = 2.0;
    int warmup_rounds = 12;
    int probe_interval = 32;
    int sliding_window = 2048;
    int min_window_floor = 64;
};

struct AdaptivePauseState {
    double acc_ema = -1.0;
    bool paused = false;
    int solo_since_probe = 0;
    int64_t draft_rounds = 0;
    int64_t solo_rounds = 0;
    int64_t pauses = 0;
};

struct DraftLoadBudgetIn {
    bool full_without = false;
    bool full_with = false;
    double tier_budget_mib = 0.0;
    double drafter_mib = 0.0;
    bool below_slow_arch = false;
    bool allow_slow_hybrid_exception = false;
    bool user_on = false;
    bool user_off = false;
    double tier_cut_limit = kDefaultTierCutLimit;
};

struct DraftLoadBudgetOut {
    bool load = true;
    bool residency_veto = false;
    bool to_hybrid = false;
    double tier_cut = 0.0;
};

// ---------------------------------------------------------------------------
// Portable scalar / bitwise helpers (zero STL, strict -Wpedantic safe)
// ---------------------------------------------------------------------------

STRATA_DF2_HD uint32_t f32_to_bits(float x) { uint32_t u = 0u; __builtin_memcpy(&u, &x, sizeof(uint32_t)); return u; }
STRATA_DF2_HD float bits_to_f32(uint32_t u) { float x = 0.0f; __builtin_memcpy(&x, &u, sizeof(float)); return x; }
STRATA_DF2_HD bool f32_isnan_bits(float x) { return (f32_to_bits(x) & 0x7FFFFFFFu) > 0x7F800000u; }
STRATA_DF2_HD bool f32_isfinite_bits(float x) { return (f32_to_bits(x) & 0x7F800000u) != 0x7F800000u; }
STRATA_DF2_HD float bf16_to_f32(uint16_t raw) { return bits_to_f32(static_cast<uint32_t>(raw) << 16); }
STRATA_DF2_HD float max_f32(float a, float b) { return f32_isnan_bits(a) ? b : (f32_isnan_bits(b) ? a : ((a >= b) ? a : b)); }
STRATA_DF2_HD float min_f32(float a, float b) { return f32_isnan_bits(a) ? b : (f32_isnan_bits(b) ? a : ((a <= b) ? a : b)); }
STRATA_DF2_HD int clamp_i32(int v, int lo, int hi) { return (v < lo) ? lo : ((v > hi) ? hi : v); }
STRATA_DF2_HD float clamp_f32(float v, float lo, float hi) { return f32_isnan_bits(v) ? lo : ((v < lo) ? lo : ((v > hi) ? hi : v)); }
STRATA_DF2_HD double clamp_prob_f64(double p) { return (!(p > 0.0)) ? 0.0 : ((p >= 1.0) ? 1.0 : p); }

STRATA_DF2_HD bool config_valid(const DFlash2Config& cfg) {
    if (cfg.block_rows < 2 || cfg.block_rows > kMaxBlockRows) return false;
    if (cfg.top_k < 1 || cfg.top_k > kMaxTopK) return false;
    if (cfg.rank < 1 || cfg.rank > kMaxRank) return false;
    if (cfg.vocab_size < 0 || cfg.sliding_window < 1) return false;
    if (f32_isnan_bits(cfg.logit_softcap) || !f32_isfinite_bits(cfg.logit_softcap) || cfg.logit_softcap < 0.0f) {
        return false;
    }
    if (f32_isnan_bits(cfg.norm_eps) || !f32_isfinite_bits(cfg.norm_eps) || cfg.norm_eps < 0.0f) {
        return false;
    }
    return true;
}

STRATA_DF2_HD bool token_id_valid(int32_t tok, int32_t vocab_size) {
    return (tok >= 0) && (vocab_size <= 0 || tok < vocab_size);
}

// ---------------------------------------------------------------------------
// Non-finite logit guards, softcapping, and vocab-subset remapping
// ---------------------------------------------------------------------------

// Guards NaN / non-finite logits to floor_val (e.g. -INFINITY).
STRATA_DF2_HD float sanitize_score(float v, float floor_val) {
    return f32_isfinite_bits(v) ? v : floor_val;
}

// Applies optional tanh logit softcap: cap * tanh(v / cap) when cap > 0.
// Non-finite handling: NaN maps to -INFINITY; +/-Inf maps to +/-cap (matching limit of tanh).
STRATA_DF2_HD float softcap_f32(float v, float cap) {
    if (f32_isnan_bits(v)) return kNegInf;
    if (!(cap > 0.0f)) return v;
    if (!f32_isfinite_bits(v)) {
        return (f32_to_bits(v) & 0x80000000u) ? -cap : cap;
    }
    return cap * tanhf(v / cap);
}

// Maps a local draft-head index into full vocabulary space via idx_map when present.
// Out-of-range or negative local indices return fallback_id (never read past idx_map).
STRATA_DF2_HD int32_t remap_vocab_id(
    int32_t local_idx, const int32_t* idx_map, int32_t map_len, int32_t fallback_id
) {
    if (local_idx < 0) return fallback_id;
    if (idx_map == nullptr) return local_idx;
    if (map_len > 0 && local_idx >= map_len) return fallback_id;
    const int32_t mapped = idx_map[local_idx];
    return (mapped >= 0) ? mapped : fallback_id;
}

// Strict total order for candidate selection:
//   - Invalid (negative) ids always lose to valid ids
//   - NaN scores always lose to non-NaN scores
//   - Strictly higher finite/infinite score wins; exact ties break to lowest token id
STRATA_DF2_HD bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
    const bool valid_a = (ia >= 0) && !f32_isnan_bits(va);
    const bool valid_b = (ib >= 0) && !f32_isnan_bits(vb);
    if (valid_a != valid_b) return valid_a;
    if (!valid_a) return false;
    if (va != vb) return va > vb;
    return ia < ib;
}

// ---------------------------------------------------------------------------
// Deterministic top-K extraction with optional vocab remapping
// ---------------------------------------------------------------------------

// Inserts (score, id) into descending sorted array cands[0..k-1] if it beats the tail.
STRATA_DF2_HD void topk_insert_sorted(
    DraftCand* cands, int k, float score, int32_t id, bool sanitize_nonfinite
) {
    if (k <= 0 || id < 0) return;
    if (sanitize_nonfinite && !f32_isfinite_bits(score)) return;
    if (f32_isnan_bits(score)) return;
    if (!better_cand(score, id, cands[k - 1].score, cands[k - 1].id)) return;
    int pos = k - 1;
    while (pos > 0 && better_cand(score, id, cands[pos - 1].score, cands[pos - 1].id)) {
        cands[pos] = cands[pos - 1];
        --pos;
    }
    cands[pos].score = score;
    cands[pos].id = id;
}

// Single-row exact top-K scan over logits[0..n_logits-1] with optional subset->full idx_map.
// Caller supplies out_cands[k] (zero hidden stack/heap allocation).
// Returns the number of valid candidates found (<= k).
STRATA_DF2_HD int topk_row_f32(
    const float* logits,
    int n_logits,
    const int32_t* idx_map,
    int k,
    bool sanitize_nonfinite,
    DraftCand* out_cands
) {
    const int kk = clamp_i32(k, 0, kMaxTopK);
    for (int i = 0; i < kk; ++i) {
        out_cands[i].score = kNegInf;
        out_cands[i].id = kInvalidToken;
    }
    if (logits == nullptr || n_logits <= 0 || kk <= 0) return 0;

    for (int i = 0; i < n_logits; ++i) {
        const float v = logits[i];
        if (f32_isnan_bits(v)) continue;
        if (sanitize_nonfinite && !f32_isfinite_bits(v)) continue;
        const int32_t id = remap_vocab_id(i, idx_map, n_logits, kInvalidToken);
        if (id < 0) continue;
        topk_insert_sorted(out_cands, kk, v, id, sanitize_nonfinite);
    }
    int count = 0;
    for (int i = 0; i < kk; ++i) {
        if (out_cands[i].id >= 0) ++count;
    }
    return count;
}

// ---------------------------------------------------------------------------
// Numerically safe log-sum-exp & full-vocab tail helpers
// ---------------------------------------------------------------------------

// Merges two online softmax (max, sum_exp) pairs while guarding (-inf - -inf) -> NaN.
STRATA_DF2_HD void merge_lse_pair(
    float m_a, float l_a, float m_b, float l_b, float& m_out, float& l_out
) {
    const bool ok_a = f32_isfinite_bits(m_a) && f32_isfinite_bits(l_a) && (l_a > 0.0f);
    const bool ok_b = f32_isfinite_bits(m_b) && f32_isfinite_bits(l_b) && (l_b > 0.0f);
    if (!ok_a && !ok_b) {
        m_out = kNegInf;
        l_out = 0.0f;
        return;
    }
    if (!ok_a) {
        m_out = m_b;
        l_out = l_b;
        return;
    }
    if (!ok_b) {
        m_out = m_a;
        l_out = l_a;
        return;
    }
    const float mn = max_f32(m_a, m_b);
    m_out = mn;
    l_out = l_a * expf(m_a - mn) + l_b * expf(m_b - mn);
}

// Subtracts the top-K winners' softcapped exponentials from the full-vocab (m_all, l_all).
// Clamps tail_l >= 0.0f to absorb FP32 cancellation rounding.
STRATA_DF2_HD void compute_tail_lse(
    float m_all, float l_all, const DraftCand* top_cands, int top_k, float softcap,
    float& tail_m, float& tail_l
) {
    if (!f32_isfinite_bits(m_all) || !f32_isfinite_bits(l_all) || !(l_all > 0.0f)) {
        tail_m = kNegInf;
        tail_l = 0.0f;
        return;
    }
    float s_top = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        if (top_cands[i].id < 0 || !f32_isfinite_bits(top_cands[i].score)) continue;
        const float cs = softcap_f32(top_cands[i].score, softcap);
        if (f32_isfinite_bits(cs)) {
            s_top += expf(cs - m_all);
        }
    }
    const float rem = l_all - s_top;
    tail_m = m_all;
    tail_l = (rem > 0.0f && f32_isfinite_bits(rem)) ? rem : 0.0f;
}

// Accumulates exact (m_all, l_all) over a full logit row after optional softcapping.
STRATA_DF2_HD void full_row_lse_f32(
    const float* logits, int n_logits, float softcap, float& m_out, float& l_out
) {
    float mx = kNegInf;
    for (int i = 0; i < n_logits; ++i) {
        const float v = logits[i];
        if (!f32_isfinite_bits(v)) continue;
        const float sv = softcap_f32(v, softcap);
        if (sv > mx) mx = sv;
    }
    if (!f32_isfinite_bits(mx)) {
        m_out = kNegInf;
        l_out = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < n_logits; ++i) {
        const float v = logits[i];
        if (!f32_isfinite_bits(v)) continue;
        const float sv = softcap_f32(v, softcap);
        if (f32_isfinite_bits(sv)) sum += expf(sv - mx);
    }
    m_out = mx;
    l_out = f32_isfinite_bits(sum) ? sum : 0.0f;
}

// ---------------------------------------------------------------------------
// Bilinear selector scoring & probability normalization
// ---------------------------------------------------------------------------

// Scores one candidate j against prev_id using BF16 codebooks:
//   unary + sum_{k=0..rank-1} pred_cb[prev_id * rank + k] * gate[k] * succ_cb[cand_id * rank + k]
// Guards out-of-range prev_id or cand_id and non-finite outputs.
STRATA_DF2_HD float selector_bilinear_score_bf16(
    const uint16_t* pred_cb,
    const uint16_t* succ_cb,
    const float* gate_row,
    int32_t prev_id,
    int32_t cand_id,
    float unary_score,
    int rank,
    int32_t vocab_size,
    bool sanitize_nonfinite
) {
    if (!token_id_valid(cand_id, vocab_size)) return kNegInf;
    if (sanitize_nonfinite && !f32_isfinite_bits(unary_score)) return kNegInf;
    float dot = 0.0f;
    if (token_id_valid(prev_id, vocab_size) && pred_cb != nullptr && succ_cb != nullptr && gate_row != nullptr) {
        const uint16_t* pr = pred_cb + static_cast<int64_t>(prev_id) * rank;
        const uint16_t* sr = succ_cb + static_cast<int64_t>(cand_id) * rank;
        for (int k = 0; k < rank; ++k) {
            const float a = bf16_to_f32(pr[k]) * gate_row[k];
            dot += a * bf16_to_f32(sr[k]);
        }
    }
    const float s = unary_score + dot;
    if (sanitize_nonfinite && !f32_isfinite_bits(s)) return kNegInf;
    return s;
}

// FP32 codebook variant of selector_bilinear_score (host parity and non-BF16 tests).
STRATA_DF2_HD float selector_bilinear_score_f32(
    const float* pred_cb,
    const float* succ_cb,
    const float* gate_row,
    int32_t prev_id,
    int32_t cand_id,
    float unary_score,
    int rank,
    int32_t vocab_size,
    bool sanitize_nonfinite
) {
    if (!token_id_valid(cand_id, vocab_size)) return kNegInf;
    if (sanitize_nonfinite && !f32_isfinite_bits(unary_score)) return kNegInf;
    float dot = 0.0f;
    if (token_id_valid(prev_id, vocab_size) && pred_cb != nullptr && succ_cb != nullptr && gate_row != nullptr) {
        const float* pr = pred_cb + static_cast<int64_t>(prev_id) * rank;
        const float* sr = succ_cb + static_cast<int64_t>(cand_id) * rank;
        for (int k = 0; k < rank; ++k) {
            dot += (pr[k] * gate_row[k]) * sr[k];
        }
    }
    const float s = unary_score + dot;
    if (sanitize_nonfinite && !f32_isfinite_bits(s)) return kNegInf;
    return s;
}

// Selects the winning candidate and computes its calibrated softmax probability over raw scores[0..k-1].
// Optionally writes normalized candidate probabilities to out_cand_probs[0..k-1] (caller-owned).
// Zero-mass / all-NaN / all-Inf inputs cleanly return out_tok = -1, out_prob = 0.0f (zeroed probs).
STRATA_DF2_HD void selector_pick_and_normalize(
    const int32_t* cand_ids,
    const float* raw_scores,
    int k,
    int32_t vocab_size,
    float softcap,
    SelectorNormMode mode,
    float tail_m,
    float tail_l,
    int32_t& out_tok,
    float& out_prob,
    float* out_cand_probs
) {
    if (out_cand_probs != nullptr) {
        for (int i = 0; i < k; ++i) out_cand_probs[i] = 0.0f;
    }
    float best_sc = kNegInf;
    int32_t best_id = kInvalidToken;
    for (int i = 0; i < k; ++i) {
        const int32_t tid = cand_ids[i];
        const float sc = raw_scores[i];
        if (!token_id_valid(tid, vocab_size) || !f32_isfinite_bits(sc)) continue;
        if (better_cand(sc, tid, best_sc, best_id)) {
            best_sc = sc;
            best_id = tid;
        }
    }
    if (best_id < 0 || !f32_isfinite_bits(best_sc)) {
        out_tok = kInvalidToken;
        out_prob = 0.0f;
        return;
    }

    const float top_cap = softcap_f32(best_sc, softcap);
    float m_ref = top_cap;
    float tail_term = 0.0f;
    if (mode == SelectorNormMode::TopKPlusTail && f32_isfinite_bits(tail_m) && f32_isfinite_bits(tail_l) && tail_l > 0.0f) {
        m_ref = max_f32(top_cap, tail_m);
        tail_term = tail_l * expf(tail_m - m_ref);
    }

    float z_top = 0.0f;
    for (int i = 0; i < k; ++i) {
        const int32_t tid = cand_ids[i];
        const float sc = raw_scores[i];
        if (!token_id_valid(tid, vocab_size) || !f32_isfinite_bits(sc)) continue;
        const float cs = softcap_f32(sc, softcap);
        if (f32_isfinite_bits(cs)) z_top += expf(cs - m_ref);
    }

    const float denom_raw = z_top + tail_term;
    const float denom = (mode == SelectorNormMode::TopKOnlyZeroFloor)
        ? max_f32(denom_raw, kProbFloorEps)
        : denom_raw;
    const bool z_ok = f32_isfinite_bits(denom) && (denom > 0.0f);

    if (out_cand_probs != nullptr && z_ok) {
        const float inv_z = 1.0f / denom;
        for (int i = 0; i < k; ++i) {
            const int32_t tid = cand_ids[i];
            const float sc = raw_scores[i];
            if (!token_id_valid(tid, vocab_size) || !f32_isfinite_bits(sc)) {
                out_cand_probs[i] = 0.0f;
                continue;
            }
            const float cs = softcap_f32(sc, softcap);
            out_cand_probs[i] = f32_isfinite_bits(cs) ? (expf(cs - m_ref) * inv_z) : 0.0f;
        }
    }

    out_tok = best_id;
    out_prob = z_ok ? (expf(top_cap - m_ref) / denom) : 0.0f;
}

// Multi-step bilinear selector walk over n_drafts = block_rows - 1 rows (FP32 codebooks).
// Caller supplies scratch score_buf[top_k] (zero hidden stack/heap allocation).
// If tail_m_rows / tail_l_rows are non-null, they provide per-row tail LSE under TopKPlusTail.
STRATA_DF2_HD void selector_chain_walk_f32(
    const float* pred_cb,
    const float* succ_cb,
    const float* gate_rows,
    const int32_t* cand_ids_rows,
    const float* unary_rows,
    const float* tail_m_rows,
    const float* tail_l_rows,
    int32_t anchor_tok,
    int n_drafts,
    const DFlash2Config& cfg,
    float* score_buf,
    int32_t* out_toks,
    float* out_probs,
    float* out_cand_probs_rows
) {
    int32_t prev = anchor_tok;
    const int K = cfg.top_k;
    for (int r = 0; r < n_drafts; ++r) {
        const float* gr = gate_rows + static_cast<int64_t>(r) * cfg.rank;
        const int32_t* cids = cand_ids_rows + static_cast<int64_t>(r) * K;
        const float* urow = unary_rows + static_cast<int64_t>(r) * K;
        for (int j = 0; j < K; ++j) {
            score_buf[j] = selector_bilinear_score_f32(
                pred_cb, succ_cb, gr, prev, cids[j], urow[j],
                cfg.rank, cfg.vocab_size, cfg.sanitize_nonfinite
            );
        }
        const float tm = (tail_m_rows != nullptr) ? tail_m_rows[r] : kNegInf;
        const float tl = (tail_l_rows != nullptr) ? tail_l_rows[r] : 0.0f;
        float* cprobs = (out_cand_probs_rows != nullptr)
            ? (out_cand_probs_rows + static_cast<int64_t>(r) * K)
            : nullptr;
        int32_t pick = kInvalidToken;
        float prob = 0.0f;
        selector_pick_and_normalize(
            cids, score_buf, K, cfg.vocab_size, cfg.logit_softcap,
            cfg.norm_mode, tm, tl, pick, prob, cprobs
        );
        out_toks[r] = pick;
        out_probs[r] = prob;
        prev = pick;
    }
}

// ---------------------------------------------------------------------------
// Verify-window sizing, confidence-cap, pcum survival, and lookup-skip rules
// ---------------------------------------------------------------------------

STRATA_DF2_HD bool cost_window_applies(const WindowRuleConfig& in) {
    return in.use_mtp && in.spec_cost && !in.df2_active && !in.first_window;
}

STRATA_DF2_HD bool skip_draft_for_lookup(bool df2_active, int min_match, int lookup_k, int match) {
    return df2_active && min_match > 0 && lookup_k > 0 && match >= min_match;
}

// Computes verify window row count T in [1, cap]:
//   1. Cost-aware chain window (when active for non-DF2 drafts) or per-slot spec_min_p cutoff.
//   2. DFlash2 draft_conf cutoff: stops before the first draft where cumulative product < draft_conf.
//   3. pcum kept_rows upper clamp (when > 0).
// Non-finite or negative probabilities clamp to 0.0 (fail threshold safely instead of passing NaN).
STRATA_DF2_HD int choose_verify_window(const WindowRuleConfig& in, const float* dprob) {
    const int cap = (in.cap < 1) ? 1 : in.cap;
    int T = clamp_i32(in.start, 1, cap);
    if (cost_window_applies(in)) {
        T = clamp_i32(in.chain_rows, 1, cap);
    } else if (in.draft_on && in.spec_min_p > 0.0 && dprob != nullptr) {
        T = 1;
        while (T < cap) {
            const double p = clamp_prob_f64(static_cast<double>(dprob[T - 1]));
            if (p < in.spec_min_p) break;
            ++T;
        }
    }
    if (in.df2_active && in.draft_conf > 0.0 && dprob != nullptr) {
        T = 1;
        double chain = 1.0;
        while (T < cap) {
            const double p = clamp_prob_f64(static_cast<double>(dprob[T - 1]));
            chain *= p;
            if (chain < in.draft_conf) break;
            ++T;
        }
    }
    if (in.kept_rows > 0 && in.kept_rows < T) {
        T = in.kept_rows;
    }
    return clamp_i32(T, 1, cap);
}

// ---------------------------------------------------------------------------
// Online decile cumulative-survival calibrator (pcum)
// ---------------------------------------------------------------------------

STRATA_DF2_HD void pcum_init(PcumState& st) {
    const float prior[kPcumBins] = {0.00f, 0.02f, 0.10f, 0.09f, 0.28f, 0.33f, 0.40f, 0.58f, 0.62f, 0.92f};
    for (int i = 0; i < kPcumBins; ++i) {
        st.survival[i] = prior[i];
    }
    st.prod = 1.0;
    st.kept_rows = 0;
}

STRATA_DF2_HD int pcum_bin(double prod) {
    const double p = clamp_prob_f64(prod);
    const int b = static_cast<int>(p * 10.0);
    return clamp_i32(b, 0, kPcumBins - 1);
}

STRATA_DF2_HD bool pcum_admit_step(PcumState& st, const PcumConfig& cfg, int idx, float pj) {
    if (idx <= 0) st.prod = 1.0;
    st.kept_rows = idx + 1;
    const float p = f32_isfinite_bits(pj) ? clamp_f32(pj, 0.0f, 1.0f) : 0.0f;
    if (p < cfg.min_p) return false;
    st.prod *= static_cast<double>(p);
    const float floor_s = (idx + 1 <= 2) ? cfg.s1 : cfg.s2;
    if (st.survival[pcum_bin(st.prod)] < floor_s) return false;
    st.kept_rows = idx + 2;
    return true;
}

STRATA_DF2_HD void pcum_update(PcumState& st, const PcumConfig& cfg, const float* dprob, int n_drafts, int accepted) {
    if (dprob == nullptr || n_drafts <= 0) return;
    const float alpha = clamp_f32(cfg.alpha, 0.0f, 1.0f);
    for (int i = 0; i < n_drafts && i <= accepted; ++i) {
        double prod = 1.0;
        for (int j = 0; j <= i; ++j) {
            prod *= clamp_prob_f64(static_cast<double>(dprob[j]));
        }
        const int b = pcum_bin(prod);
        const float hit = (i < accepted) ? 1.0f : 0.0f;
        st.survival[b] = clamp_f32(st.survival[b] + alpha * (hit - st.survival[b]), 0.0f, 1.0f);
    }
}

// ---------------------------------------------------------------------------
// Adaptive EMA pause / probe / resume policy (long-context window guard)
// ---------------------------------------------------------------------------

STRATA_DF2_HD void adaptive_pause_init(AdaptivePauseState& st, const AdaptivePauseConfig& cfg, int64_t start_pos) {
    const int64_t win_lim = static_cast<int64_t>(
        (cfg.sliding_window > cfg.min_window_floor) ? cfg.sliding_window : cfg.min_window_floor
    );
    st.paused = (cfg.enabled != 0) && (start_pos > win_lim);
    st.acc_ema = st.paused ? cfg.min_acc : -1.0;
    st.solo_since_probe = 0;
    st.draft_rounds = 0;
    st.solo_rounds = 0;
    st.pauses = 0;
}

STRATA_DF2_HD bool adaptive_pause_should_solo(const AdaptivePauseState& st, const AdaptivePauseConfig& cfg) {
    return (cfg.enabled != 0) && st.paused;
}

// Advances solo counter; clears paused after probe_interval solo steps to trigger a probe draft round.
STRATA_DF2_HD bool adaptive_pause_record_solo(AdaptivePauseState& st, const AdaptivePauseConfig& cfg) {
    ++st.solo_rounds;
    ++st.solo_since_probe;
    const int interval = (cfg.probe_interval > 0) ? cfg.probe_interval : 1;
    if (st.solo_since_probe >= interval) {
        st.paused = false;
        st.solo_since_probe = 0;
        return true;
    }
    return false;
}

// Updates EMA(accepted) after a draft round and applies pause/resume hysteresis beyond sliding_window.
STRATA_DF2_HD void adaptive_pause_update_draft(
    AdaptivePauseState& st, const AdaptivePauseConfig& cfg, int accepted, int64_t new_pos
) {
    st.solo_since_probe = 0;
    ++st.draft_rounds;
    if (cfg.enabled == 0) return;

    const double acc = static_cast<double>((accepted > 0) ? accepted : 0);
    const double alpha = (cfg.ema_alpha > 0.0 && cfg.ema_alpha <= 1.0) ? cfg.ema_alpha : 0.1;
    const bool was_paused = st.paused;
    st.acc_ema = (st.acc_ema < 0.0) ? acc : (alpha * acc + (1.0 - alpha) * st.acc_ema);

    const int64_t win_lim = static_cast<int64_t>(
        (cfg.sliding_window > cfg.min_window_floor) ? cfg.sliding_window : cfg.min_window_floor
    );
    if (was_paused) {
        if (acc >= cfg.min_acc + cfg.resume_bonus) {
            st.paused = false;
        } else {
            ++st.pauses;
        }
    } else if (new_pos > win_lim && st.draft_rounds >= static_cast<int64_t>(cfg.warmup_rounds) &&
               st.acc_ema < cfg.min_acc) {
        st.paused = true;
        ++st.pauses;
    }
}

// ---------------------------------------------------------------------------
// Hardware window cap & residency/context load-budget rules
// ---------------------------------------------------------------------------

STRATA_DF2_HD int dflash2_auto_cap(bool uma, int cc_major, int cc_minor, uint64_t vram_bytes) {
    if (uma) return 8;
    if (cc_major == 12) {
        const bool desktop_w8 = (cc_minor == 0) && (vram_bytes >= kDesktopW8CardBytes);
        return desktop_w8 ? 8 : 6;
    }
    return 0;
}

STRATA_DF2_HD bool dflash2_small_nvidia(bool cuda, uint64_t total_bytes) {
    return cuda && (total_bytes < kSmallCardMaxBytes);
}

STRATA_DF2_HD DraftLoadBudgetOut eval_draft_load_budget(const DraftLoadBudgetIn& in) {
    DraftLoadBudgetOut out{};
    if (in.user_off) {
        out.load = false;
        return out;
    }
    out.to_hybrid = in.full_without && !in.full_with;
    out.tier_cut = (!in.full_without && in.tier_budget_mib > 0.0)
        ? (in.drafter_mib / in.tier_budget_mib)
        : 0.0;
    if (in.user_on) {
        out.load = true;
        return out;
    }
    if (out.to_hybrid || out.tier_cut >= in.tier_cut_limit) {
        out.load = false;
        out.residency_veto = true;
    }
    if (in.below_slow_arch && !in.allow_slow_hybrid_exception && !in.full_without) {
        out.load = false;
        out.residency_veto = true;
    }
    return out;
}

STRATA_DF2_HD bool is_plain_step_by_ctx(
    bool hybrid, int ctx_pos, bool user_on, int sm_cc,
    int hybrid_limit = kDefaultPlainCtxHybrid, int slow_limit = kDefaultPlainCtxSlowArch
) {
    if (user_on) return false;
    if (hybrid) return ctx_pos >= hybrid_limit;
    if (sm_cc > 0 && sm_cc < kDefaultSlowArchBelowCc) return ctx_pos >= slow_limit;
    return false;
}

STRATA_DF2_HD bool draft_prob_accepted(float u_acc, float p_tok, float q_tok, AcceptCompare cmp) {
    if (!(p_tok > 0.0f) || !(q_tok > 0.0f) || !f32_isfinite_bits(u_acc) ||
        !f32_isfinite_bits(p_tok) || !f32_isfinite_bits(q_tok)) {
        return false;
    }
    const double lhs = static_cast<double>(u_acc) * static_cast<double>(q_tok);
    const double rhs = static_cast<double>(p_tok);
    return (cmp == AcceptCompare::LessOrEqual) ? (lhs <= rhs) : (lhs < rhs);
}

} // namespace strata::primitives::dflash2
