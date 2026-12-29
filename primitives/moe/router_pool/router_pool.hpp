// primitives/moe/router_pool/router_pool.hpp - Canonical header-only MoE router & combine/pool primitive.
//
// Shared header-only helpers in namespace strata::primitives::router_pool:
//   - Zero STL / heap dependencies (no <cstring>, <vector>, <string>, <algorithm>, malloc/new; uses __builtin_memcpy)
//   - Zero -fgpu-rdc requirement (all helpers __host__ __device__ __forceinline__ under CUDA/HIP)
//   - Compiles cleanly under plain host g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror and HIP/CUDA
//   - Captures every real cross-family diff in a small POD RouterConfig / CombineConfig (zero model-name branches):
//       1. GateMode::Softmax (FP32 or FP64 exp/sum over all experts) vs GateMode::Sigmoid (safe +/-88 clamp)
//       2. BiasSpace::None vs BiasSpace::Score (sigmoid(x) + bias) vs BiasSpace::Logit (x + bias)
//       3. NaNPolicy::PropagateSkip (strict > skips NaN) vs NaNPolicy::ReplaceNegFltMax (NaN -> -FLT_MAX)
//       4. Deterministic top-k tie-break: strictly higher selection key wins, ties break to lowest expert index
//       5. RenormMode::ClampMin (max(sum, 2^-14)), ZeroIfNonPos (sum>0 ? scale/sum : 0), AddEps (scale/(sum+eps))
//       6. Resident-mask handling: None, MaskBefore (exclude non-resident pre-select), ZeroWeightAfter,
//          plus confidence-gated tail swap (rank range [lo, hi], tau_rank_weight, tau_cum_mass, logit margin)
//       7. Combine / shared-expert pooling: fixed router-order weighted sum, optional per-expert tail scale,
//          optional hit-row override/add, optional unscaled or sigmoid-gated shared expert addition
//       8. Deterministic route packing (histogram, exclusive scan, scatter, M=4 tiles; OOB expert id clamps to 0)
//       9. Activation helpers: situ (tanh-gated SiLU * tanh-capped up) and clamped_relu2 (tanh-capped BF16^2)
#pragma once

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__forceinline__)
#define STRATA_ROUTER_HD __host__ __device__ __forceinline__
#define STRATA_ROUTER_D  __device__ __forceinline__
#else
#define STRATA_ROUTER_HD __host__ __device__ __attribute__((always_inline)) inline
#define STRATA_ROUTER_D  __device__ __attribute__((always_inline)) inline
#endif
#else
#define STRATA_ROUTER_HD inline
#define STRATA_ROUTER_D  inline
#endif

namespace strata::primitives::router_pool {

static constexpr int32_t kInvalidExpert = 0x7FFFFFFF;
static constexpr float kFltMax = 3.402823466e+38f;
static constexpr float kNegFltMax = -3.402823466e+38f;
static constexpr float kDefaultMinWeightSum = 6.103515625e-5f; // 2^-14
static constexpr float kDefaultRenormEps = 1e-20f;
static constexpr int kMaxTopK = 64;

enum class GateMode : uint8_t {
    Softmax = 0, // exp(logit - max) / sum_e exp(logit - max)
    Sigmoid = 1, // 1 / (1 + exp(-logit)) with finite/overflow clamping
};

enum class BiasSpace : uint8_t {
    None = 0,  // Selection key equals gate score
    Score = 1, // Selection key equals gate_score + bias
    Logit = 2, // Selection key equals raw_logit + bias (weight still uses gate_score)
};

enum class NaNPolicy : uint8_t {
    PropagateSkip = 0,    // NaN fails strict > compare (never selected if any valid entry exists)
    ReplaceNegFltMax = 1, // Replace NaN score/key with -FLT_MAX (and +/-inf with +/-FLT_MAX)
};

enum class RenormMode : uint8_t {
    ClampMin = 0,     // routed_scale / max(sum, clamp_min)   (e.g. 2^-14)
    ZeroIfNonPos = 1, // sum > 0 ? (routed_scale / sum) : 0
    AddEps = 2,       // routed_scale / (sum + renorm_eps)    (e.g. 1e-20f)
    None = 3,         // Keep unnormalized selected gate scores scaled by routed_scale
};

enum class ResMaskMode : uint8_t {
    None = 0,
    MaskBefore = 1,      // Exclude non-resident experts before top-k selection
    ZeroWeightAfter = 2, // Select across all experts, zero non-resident weights after renorm
};

enum class SharedGateMode : uint8_t {
    None = 0,         // No shared expert contribution
    Unscaled = 1,     // sum += shared[col]
    SigmoidGated = 2, // sum += mul_rn(shared[col], sigmoid(shared_gate_logit))
};

struct RouterConfig {
    int n_expert = 512;
    int top_k = 10;
    float routed_scale = 1.0f;
    float clamp_min = kDefaultMinWeightSum;
    float renorm_eps = kDefaultRenormEps;
    bool accum_f64 = false;
    bool sanitize_bias_nan = true;
    bool safe_sigmoid = true;
    GateMode gate_mode = GateMode::Softmax;
    BiasSpace bias_space = BiasSpace::None;
    NaNPolicy nan_policy = NaNPolicy::ReplaceNegFltMax;
    RenormMode renorm_mode = RenormMode::ClampMin;
    ResMaskMode res_mask_mode = ResMaskMode::None;
};

struct ResidentSwapConfig {
    int rank_lo = 6;
    int rank_hi = 9;
    float logit_margin = 0.0f;
    float tau_rank_weight = 0.080f;
    float tau_cum_mass = 0.140f;
};

struct CombineConfig {
    int top_k = 10;
    bool zero_add_hits = false;
    bool use_expert_tail_scale = false;
    SharedGateMode shared_gate_mode = SharedGateMode::None;
};

// ---------------------------------------------------------------------------
// Config helpers & factory presets (pure math profiles, no model names)
// ---------------------------------------------------------------------------

STRATA_ROUTER_HD bool router_config_valid(const RouterConfig& cfg) {
    if (cfg.n_expert <= 0 || cfg.top_k <= 0 || cfg.top_k > kMaxTopK || cfg.top_k > cfg.n_expert) {
        return false;
    }
    if (cfg.clamp_min < 0.0f || cfg.renorm_eps < 0.0f) {
        return false;
    }
    return true;
}

STRATA_ROUTER_HD RouterConfig make_softmax_router_config(
    int n_expert, int top_k, bool accum_f64, bool replace_nan_neg_flt_max
) {
    RouterConfig c{};
    c.n_expert = n_expert;
    c.top_k = top_k;
    c.routed_scale = 1.0f;
    c.clamp_min = kDefaultMinWeightSum;
    c.accum_f64 = accum_f64;
    c.gate_mode = GateMode::Softmax;
    c.bias_space = BiasSpace::None;
    c.nan_policy = replace_nan_neg_flt_max ? NaNPolicy::ReplaceNegFltMax : NaNPolicy::PropagateSkip;
    c.renorm_mode = RenormMode::ClampMin;
    c.res_mask_mode = ResMaskMode::None;
    return c;
}

STRATA_ROUTER_HD RouterConfig make_sigmoid_router_config(
    int n_expert, int top_k, float routed_scale, BiasSpace bias_space,
    RenormMode renorm_mode, ResMaskMode res_mask_mode
) {
    RouterConfig c{};
    c.n_expert = n_expert;
    c.top_k = top_k;
    c.routed_scale = routed_scale;
    c.renorm_eps = kDefaultRenormEps;
    c.accum_f64 = false;
    c.sanitize_bias_nan = true;
    c.safe_sigmoid = true;
    c.gate_mode = GateMode::Sigmoid;
    c.bias_space = bias_space;
    c.nan_policy = NaNPolicy::ReplaceNegFltMax;
    c.renorm_mode = renorm_mode;
    c.res_mask_mode = res_mask_mode;
    return c;
}

// ---------------------------------------------------------------------------
// Portable scalar math, NaN sanitization, and BF16 rounding
// ---------------------------------------------------------------------------

STRATA_ROUTER_HD float f32_add_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

STRATA_ROUTER_HD float f32_mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

STRATA_ROUTER_HD float f32_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

STRATA_ROUTER_HD uint32_t f32_to_bits(float x) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &x, sizeof(uint32_t));
    return u;
}

STRATA_ROUTER_HD float bits_to_f32(uint32_t u) {
    float x = 0.0f;
    __builtin_memcpy(&x, &u, sizeof(float));
    return x;
}

STRATA_ROUTER_HD bool f32_isnan_bits(float x) {
    return (f32_to_bits(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

STRATA_ROUTER_HD bool f32_isfinite_bits(float x) {
    return (f32_to_bits(x) & 0x7F800000u) != 0x7F800000u;
}

STRATA_ROUTER_HD float max_f32(float a, float b) {
    return (a >= b) ? a : b;
}

STRATA_ROUTER_HD float f32_bf16_round(float x) {
    const uint32_t i = f32_to_bits(x);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) {
        return bits_to_f32((i | 0x00400000u) & 0xFFFF0000u);
    }
    const uint32_t bias = 0x7FFFu + ((i >> 16) & 1u);
    return bits_to_f32((i + bias) & 0xFFFF0000u);
}

STRATA_ROUTER_HD float sanitize_router_key(float v) {
    if (f32_isnan_bits(v)) {
        return kNegFltMax;
    }
    if (!f32_isfinite_bits(v)) {
        return (f32_to_bits(v) & 0x80000000u) ? kNegFltMax : kFltMax;
    }
    return v;
}

STRATA_ROUTER_HD float sigmoid_raw(float x) {
    return 1.0f / (1.0f + expf(-x));
}

STRATA_ROUTER_HD float safe_sigmoid(float lg) {
    if (f32_isnan_bits(lg)) {
        return 0.0f;
    }
    if (!f32_isfinite_bits(lg)) {
        return (f32_to_bits(lg) & 0x80000000u) ? 0.0f : 1.0f;
    }
    if (lg <= -88.0f) {
        return 0.0f;
    }
    if (lg >= 88.0f) {
        return 1.0f;
    }
    const float s = sigmoid_raw(lg);
    return f32_isfinite_bits(s) ? s : 0.0f;
}

// ---------------------------------------------------------------------------
// Deterministic total-order pair comparator & renormalization helpers
// ---------------------------------------------------------------------------

// Higher key wins; exact ties break in favor of the lower expert index.
// Sentinel kInvalidExpert always loses to any valid candidate.
STRATA_ROUTER_HD bool better_pair(float key_a, int32_t idx_a, float key_b, int32_t idx_b) {
    const bool va = (idx_a != kInvalidExpert) && (idx_a >= 0);
    const bool vb = (idx_b != kInvalidExpert) && (idx_b >= 0);
    if (va != vb) {
        return va;
    }
    if (!va) {
        return false;
    }
    if (key_a != key_b) {
        return key_a > key_b;
    }
    return idx_a < idx_b;
}

// Fast monotonic bracket test for parallel FP64 softmax reciprocal:
// Returns true iff [tot*(1-2^-40), tot*(1+2^-40)] maps to a single float32 reciprocal.
STRATA_ROUTER_HD bool softmax_inv_bracket_exact_f64(double tree_sum, float& out_inv) {
    if (!(tree_sum >= 1.0) || !(tree_sum < 1e300)) {
        return false;
    }
    const double lo = tree_sum * (1.0 - 0x1p-40);
    const double hi = tree_sum * (1.0 + 0x1p-40);
    const float f_lo = static_cast<float>(1.0 / hi);
    const float f_hi = static_cast<float>(1.0 / lo);
    if (f_lo == f_hi) {
        out_inv = f_lo;
        return true;
    }
    return false;
}

STRATA_ROUTER_HD float compute_renorm_scale_f32(float sum_w, const RouterConfig& cfg) {
    if (cfg.renorm_mode == RenormMode::None) {
        return cfg.routed_scale;
    }
    if (cfg.renorm_mode == RenormMode::ClampMin) {
        const float denom = max_f32(sum_w, cfg.clamp_min);
        return (denom > 0.0f) ? (cfg.routed_scale / denom) : 0.0f;
    }
    if (cfg.renorm_mode == RenormMode::ZeroIfNonPos) {
        return (sum_w > 0.0f) ? (cfg.routed_scale / sum_w) : 0.0f;
    }
    // RenormMode::AddEps
    return cfg.routed_scale / (sum_w + cfg.renorm_eps);
}

STRATA_ROUTER_HD double compute_renorm_denom_f64(double sum_w, const RouterConfig& cfg) {
    if (cfg.renorm_mode == RenormMode::ClampMin) {
        const double cm = static_cast<double>(cfg.clamp_min);
        return (sum_w >= cm) ? sum_w : cm;
    }
    if (cfg.renorm_mode == RenormMode::AddEps) {
        return sum_w + static_cast<double>(cfg.renorm_eps);
    }
    return sum_w;
}

STRATA_ROUTER_HD float compute_selection_key(
    float raw_logit, float score, float bias, const RouterConfig& cfg
) {
    const float b = (cfg.sanitize_bias_nan && f32_isnan_bits(bias)) ? 0.0f : bias;
    float key = score;
    if (cfg.bias_space == BiasSpace::Score) {
        key = score + b;
    } else if (cfg.bias_space == BiasSpace::Logit) {
        key = raw_logit + b;
    }
    return (cfg.nan_policy == NaNPolicy::ReplaceNegFltMax) ? sanitize_router_key(key) : key;
}

// ---------------------------------------------------------------------------
// Single-row gating, deterministic top-k, and renormalization
//
// Caller supplies scratch arrays score_buf[n_expert] and key_buf[n_expert]
// (zero hidden stack/heap allocation).
// Returns number of valid ranks written (may be < top_k if all remaining keys are NaN
// under NaNPolicy::PropagateSkip).
// ---------------------------------------------------------------------------

STRATA_ROUTER_HD int route_row_scores_and_keys(
    const float* logits,
    const float* biases,
    const uint8_t* res_mask,
    float* score_buf,
    float* key_buf,
    const RouterConfig& cfg
) {
    const int E = cfg.n_expert;
    const bool mask_before = (cfg.res_mask_mode == ResMaskMode::MaskBefore) && (res_mask != nullptr);

    if (cfg.gate_mode == GateMode::Softmax) {
        float mx = -INFINITY;
        for (int e = 0; e < E; ++e) {
            if (mask_before && res_mask[e] == 0u) {
                continue;
            }
            const float v = logits[e];
            if (v > mx) {
                mx = v;
            }
        }
        float inv = 0.0f;
        if (cfg.accum_f64) {
            double sum = 0.0;
            for (int e = 0; e < E; ++e) {
                if (mask_before && res_mask[e] == 0u) {
                    score_buf[e] = 0.0f;
                    key_buf[e] = kNegFltMax;
                    continue;
                }
                const double ex = exp(static_cast<double>(logits[e]) - static_cast<double>(mx));
                score_buf[e] = static_cast<float>(ex);
                sum += ex;
            }
            inv = static_cast<float>(1.0 / sum);
        } else {
            float sum = 0.0f;
            for (int e = 0; e < E; ++e) {
                if (mask_before && res_mask[e] == 0u) {
                    score_buf[e] = 0.0f;
                    key_buf[e] = kNegFltMax;
                    continue;
                }
                const float ex = expf(logits[e] - mx);
                score_buf[e] = ex;
                sum += ex;
            }
            inv = 1.0f / sum;
        }
        for (int e = 0; e < E; ++e) {
            if (mask_before && res_mask[e] == 0u) {
                continue;
            }
            float p = score_buf[e] * inv;
            if (cfg.nan_policy == NaNPolicy::ReplaceNegFltMax && f32_isnan_bits(p)) {
                p = kNegFltMax;
            }
            score_buf[e] = p;
            const float b = (biases != nullptr) ? biases[e] : 0.0f;
            key_buf[e] = compute_selection_key(logits[e], p, b, cfg);
        }
        return E;
    }

    // GateMode::Sigmoid
    for (int e = 0; e < E; ++e) {
        if (mask_before && res_mask[e] == 0u) {
            score_buf[e] = 0.0f;
            key_buf[e] = kNegFltMax;
            continue;
        }
        const float lg = logits[e];
        const float sc = cfg.safe_sigmoid ? safe_sigmoid(lg) : sigmoid_raw(lg);
        const float b = (biases != nullptr) ? biases[e] : 0.0f;
        score_buf[e] = sc;
        key_buf[e] = compute_selection_key(lg, sc, b, cfg);
    }
    return E;
}

STRATA_ROUTER_HD int route_row_topk_f32(
    const float* logits,
    const float* biases,
    const uint8_t* res_mask,
    bool row_active,
    float* score_buf,
    float* key_buf,
    int32_t* out_ids,
    float* out_weights,
    const RouterConfig& cfg
) {
    const int E = cfg.n_expert;
    const int K = cfg.top_k;
    if (!row_active) {
        for (int k = 0; k < K; ++k) {
            out_ids[k] = 0;
            out_weights[k] = 0.0f;
        }
        return K;
    }

    route_row_scores_and_keys(logits, biases, res_mask, score_buf, key_buf, cfg);

    const bool mask_before = (cfg.res_mask_mode == ResMaskMode::MaskBefore) && (res_mask != nullptr);
    int n_sel = 0;
    for (int k = 0; k < K; ++k) {
        float best_key = -INFINITY;
        int32_t best_idx = kInvalidExpert;
        for (int e = 0; e < E; ++e) {
            if (mask_before && res_mask[e] == 0u) {
                continue;
            }
            const float ke = key_buf[e];
            if (ke > best_key || (ke == best_key && e < best_idx)) {
                best_key = ke;
                best_idx = e;
            }
        }
        if (best_idx == kInvalidExpert) {
            break;
        }
        out_ids[k] = best_idx;
        out_weights[k] = score_buf[best_idx];
        key_buf[best_idx] = -INFINITY;
        ++n_sel;
    }

    // Renormalize in fixed rank order 0..n_sel-1
    if (cfg.accum_f64 && cfg.renorm_mode != RenormMode::None) {
        double sum = 0.0;
        for (int k = 0; k < n_sel; ++k) {
            sum += static_cast<double>(out_weights[k]);
        }
        const double denom = compute_renorm_denom_f64(sum, cfg);
        const double rscale = static_cast<double>(cfg.routed_scale);
        for (int k = 0; k < n_sel; ++k) {
            const float w = (denom > 0.0 || cfg.renorm_mode == RenormMode::AddEps)
                ? static_cast<float>((static_cast<double>(out_weights[k]) * rscale) / denom)
                : 0.0f;
            out_weights[k] = w;
        }
    } else {
        float sum = 0.0f;
        for (int k = 0; k < n_sel; ++k) {
            sum += out_weights[k];
        }
        const float sc = compute_renorm_scale_f32(sum, cfg);
        for (int k = 0; k < n_sel; ++k) {
            out_weights[k] = out_weights[k] * sc;
        }
    }

    if (cfg.res_mask_mode == ResMaskMode::ZeroWeightAfter && res_mask != nullptr) {
        for (int k = 0; k < n_sel; ++k) {
            const int32_t eid = out_ids[k];
            if (eid < 0 || eid >= E || res_mask[eid] == 0u) {
                out_weights[k] = 0.0f;
            }
        }
    }
    return n_sel;
}

// ---------------------------------------------------------------------------
// Confidence-gated residency-biased tail swap (optional post-router pass)
//
// For ranks [rank_lo, rank_hi], replaces a non-resident expert e with the best
// non-selected resident expert bi when:
//   - e is not already in kept_cold_bits (another token in window already fetches e)
//   - w_orig[r] <= tau_rank_weight and (swapped_mass + w_orig[r]) <= tau_cum_mass
//   - logits[e] - logits[bi] <= logit_margin
// If any swap occurred, recomputes out_weights as softmax over the final top_k raw logits.
// Caller supplies kept_cold_bits[(n_expert + 31) / 32] (may be null to disable shield 1).
// Returns number of swaps performed.
// ---------------------------------------------------------------------------

STRATA_ROUTER_HD bool bitset_test(const uint32_t* bits, int idx) {
    return ((bits[static_cast<uint32_t>(idx) >> 5] >> (idx & 31)) & 1u) != 0u;
}

STRATA_ROUTER_HD void bitset_set(uint32_t* bits, int idx) {
    bits[static_cast<uint32_t>(idx) >> 5] |= (1u << (idx & 31));
}

STRATA_ROUTER_HD int apply_resident_tail_swap(
    const float* logits,
    const int32_t* res_flag,
    int32_t* ids,
    float* weights,
    uint32_t* kept_cold_bits,
    int n_expert,
    int top_k,
    const ResidentSwapConfig& scfg
) {
    if (kept_cold_bits != nullptr) {
        for (int r = 0; r < top_k; ++r) {
            const int32_t e = ids[r];
            if (r < scfg.rank_lo && res_flag[e] < 0) {
                bitset_set(kept_cold_bits, e);
            }
        }
    }

    float swapped_mass = 0.0f;
    int swaps = 0;
    for (int r = scfg.rank_lo; r <= scfg.rank_hi && r < top_k; ++r) {
        const int32_t e = ids[r];
        if (res_flag[e] >= 0) {
            continue;
        }
        const bool already_fetched = (kept_cold_bits != nullptr) && bitset_test(kept_cold_bits, e);
        const float wr = weights[r];
        if (already_fetched || wr > scfg.tau_rank_weight || (swapped_mass + wr) > scfg.tau_cum_mass) {
            if (kept_cold_bits != nullptr) {
                bitset_set(kept_cold_bits, e);
            }
            continue;
        }
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (int cand = 0; cand < n_expert; ++cand) {
            if (res_flag[cand] < 0) {
                continue;
            }
            bool taken = false;
            for (int j = 0; j < top_k; ++j) {
                if (ids[j] == cand) {
                    taken = true;
                    break;
                }
            }
            if (taken) {
                continue;
            }
            const float lv = logits[cand];
            if (lv > best_v || (lv == best_v && (best_i < 0 || cand < best_i))) {
                best_v = lv;
                best_i = cand;
            }
        }
        if (best_i >= 0 && (logits[e] - best_v) <= scfg.logit_margin) {
            ids[r] = best_i;
            swapped_mass += wr;
            ++swaps;
        } else if (kept_cold_bits != nullptr) {
            bitset_set(kept_cold_bits, e);
        }
    }

    if (swaps > 0) {
        float mx = -INFINITY;
        for (int r = 0; r < top_k; ++r) {
            mx = max_f32(mx, logits[ids[r]]);
        }
        float sum = 0.0f;
        float ex[kMaxTopK];
        for (int r = 0; r < top_k; ++r) {
            ex[r] = expf(logits[ids[r]] - mx);
            sum += ex[r];
        }
        for (int r = 0; r < top_k; ++r) {
            weights[r] = ex[r] / sum;
        }
    }
    return swaps;
}

// ---------------------------------------------------------------------------
// MoE combine, shared-expert pooling, activations, and deterministic route packing
// ---------------------------------------------------------------------------

// Tanh-gated SiLU * tanh-capped up activation.
STRATA_ROUTER_HD float situ_act(float g, float u) {
    return (4.0f * tanhf(g * 0.25f) / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
}

// Clamped ReLU^2 activation with optional BF16 rounding before squaring.
STRATA_ROUTER_HD float clamped_relu2(float x, float clamp_scale, float inv_clamp, bool round_bf16) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    float c = clamp_scale * tanhf(x * inv_clamp);
    if (round_bf16) {
        c = f32_bf16_round(c);
    }
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// Power-of-2 overflow-guard shift exponent for FP16 block sums (ds.y <= 65504).
STRATA_ROUTER_HD int half_sum_guard_shift(float max_metric) {
    if (!(max_metric > 32768.0f)) {
        return 0;
    }
    return static_cast<int>(ceilf(log2f(max_metric / 32768.0f)));
}

// Combines a single output element across k routed experts in fixed rank order 0..k-1:
//   - Optional zero_add_hits (0.0f + part) rounding boundary
//   - Optional per-expert tail scale (w * expert_tail_scale[ids[r]])
//   - Optional shared expert addition (Unscaled or SigmoidGated with rounded mul_rn)
STRATA_ROUTER_HD float moe_combine_elem(
    const float* parts_tok,
    const float* weights_tok,
    const int32_t* ids_tok,
    const float* expert_tail_scales,
    const float* shared_tok,
    float shared_gate_logit,
    int64_t width,
    int64_t col,
    const CombineConfig& cfg
) {
    const int k = cfg.top_k;
    float p0 = parts_tok[col];
    if (cfg.zero_add_hits) {
        p0 = f32_add_rn(0.0f, p0);
    }
    const float w0 = (cfg.use_expert_tail_scale && expert_tail_scales != nullptr && ids_tok != nullptr)
        ? (weights_tok[0] * expert_tail_scales[ids_tok[0]])
        : weights_tok[0];
    float sum = f32_mul_rn(p0, w0);
    for (int r = 1; r < k; ++r) {
        float pr = parts_tok[static_cast<int64_t>(r) * width + col];
        if (cfg.zero_add_hits) {
            pr = f32_add_rn(0.0f, pr);
        }
        const float wr = (cfg.use_expert_tail_scale && expert_tail_scales != nullptr && ids_tok != nullptr)
            ? (weights_tok[r] * expert_tail_scales[ids_tok[r]])
            : weights_tok[r];
        sum = f32_fma(pr, wr, sum);
    }
    if (shared_tok != nullptr) {
        if (cfg.shared_gate_mode == SharedGateMode::SigmoidGated) {
            const float g = 1.0f / (1.0f + expf(-shared_gate_logit));
            sum = f32_add_rn(sum, f32_mul_rn(shared_tok[col], g));
        } else if (cfg.shared_gate_mode == SharedGateMode::Unscaled) {
            sum = f32_add_rn(sum, shared_tok[col]);
        }
    }
    return sum;
}

STRATA_ROUTER_HD void moe_combine_row(
    const float* parts_tok,
    const float* weights_tok,
    const int32_t* ids_tok,
    const float* expert_tail_scales,
    const float* shared_tok,
    float shared_gate_logit,
    float* out_tok,
    int64_t width,
    const CombineConfig& cfg
) {
    for (int64_t col = 0; col < width; ++col) {
        out_tok[col] = moe_combine_elem(
            parts_tok, weights_tok, ids_tok, expert_tail_scales,
            shared_tok, shared_gate_logit, width, col, cfg
        );
    }
}

// Deterministic expert route packing into fixed-tile batches (no atomics, route-order stable).
// Out-of-range expert ids clamp to 0.
// Caller supplies scratch cnt[n_expert], off[n_expert + 1], tile_off[n_expert + 1].
// Returns total number of tiles emitted.
STRATA_ROUTER_HD int pack_expert_routes_deterministic(
    const int32_t* ids,
    const float* weights,
    int routes,
    int top_k,
    int n_expert,
    int tile_m,
    int* cnt,
    int* off,
    int* tile_off,
    int32_t* sorted_tok,
    int32_t* sorted_e,
    float* sorted_w,
    int32_t* tok_to_sorted,
    int32_t* tile_e,
    int32_t* tile_cnt,
    int32_t* tile_row0
) {
    for (int e = 0; e < n_expert; ++e) {
        cnt[e] = 0;
    }
    for (int i = 0; i < routes; ++i) {
        int ei = ids[i];
        if (ei < 0 || ei >= n_expert) {
            ei = 0;
        }
        cnt[ei] += 1;
    }
    int c = 0;
    int tc = 0;
    for (int e = 0; e < n_expert; ++e) {
        off[e] = c;
        c += cnt[e];
        tile_off[e] = tc;
        tc += (cnt[e] + tile_m - 1) / tile_m;
    }
    off[n_expert] = c;
    tile_off[n_expert] = tc;

    for (int e = 0; e < n_expert; ++e) {
        const int lo = off[e];
        const int n = cnt[e];
        int fill = 0;
        for (int i = 0; i < routes; ++i) {
            int ei = ids[i];
            if (ei < 0 || ei >= n_expert) {
                ei = 0;
            }
            if (ei != e) {
                continue;
            }
            const int p = lo + fill;
            fill += 1;
            sorted_tok[p] = i / top_k;
            sorted_e[p] = e;
            sorted_w[p] = weights[i];
            tok_to_sorted[i] = p;
        }
        const int t0 = tile_off[e];
        const int nt = (n + tile_m - 1) / tile_m;
        for (int q = 0; q < nt; ++q) {
            tile_e[t0 + q] = e;
            const int rem = n - q * tile_m;
            tile_cnt[t0 + q] = (rem < tile_m) ? rem : tile_m;
            tile_row0[t0 + q] = lo + q * tile_m;
        }
    }
    return tc;
}

} // namespace strata::primitives::router_pool
