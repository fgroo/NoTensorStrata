// primitives/attn/sparse_indexer/sparse_indexer.hpp - Canonical header-only sparse-attention indexer primitive.
//
// Shared header-only helpers in namespace strata::primitives::sparse_indexer:
//   - Zero STL / heap dependencies (no <cstring>, <vector>, <algorithm>, malloc/new; uses __builtin_memcpy)
//   - Zero -fgpu-rdc requirement (all helpers __host__ __device__ __forceinline__ under CUDA/HIP)
//   - Compiles cleanly under plain host g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror and HIP/CUDA
//   - Captures real cross-family diffs in a small POD IndexerConfig (zero model-name branches):
//       1. WeightMode::Unweighted (sum_h relu(q_h . k)) vs WeightMode::Weighted (sum_h (w_h * w_scale) * relu(q_h . k))
//       2. PoolMode::MeanPool (fixed-stride mean) vs PoolMode::SoftmaxGated (softmax(gate+ape)*val) vs PoolMode::None
//       3. RopeLayout::None (nope) vs SplitHalfLow ([0, n_rot)) vs InterleavedHigh ([dim - n_rot, dim))
//       4. TailBiasMode::None vs ForceLastPartial (add finite tail_bias, e.g. 1e9f, to trailing partial block)
//       5. Sortable IEEE-754 order key: normalize_neg_zero_nan (NaN -> 0, -0 -> +0) vs raw bit-flip bijection
//       6. Selection granularity: cell-weighted blocks vs unit-weight pools + optional own-group append
//       7. Optional dual-half split-D FP32 accumulation and min/max bounding-envelope upper-bound pruning
#pragma once

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__forceinline__)
#define STRATA_SPARSE_IDX_HD __host__ __device__ __forceinline__
#define STRATA_SPARSE_IDX_D  __device__ __forceinline__
#else
#define STRATA_SPARSE_IDX_HD __host__ __device__ __attribute__((always_inline)) inline
#define STRATA_SPARSE_IDX_D  __device__ __attribute__((always_inline)) inline
#endif
#else
#define STRATA_SPARSE_IDX_HD inline
#define STRATA_SPARSE_IDX_D  inline
#endif

namespace strata::primitives::sparse_indexer {

static constexpr int kMaxPoolBlock = 16;

enum class WeightMode : uint8_t {
    Unweighted = 0, // sum_h relu(q_h . k)
    Weighted = 1,   // sum_h (w_h * w_scale) * relu(q_h . k)
};

enum class PoolMode : uint8_t {
    MeanPool = 0,     // Arithmetic mean over block_stride rows
    SoftmaxGated = 1, // Softmax(gate + ape) weighted sum over block_stride value rows
    None = 2,         // Token-level keys (no pooling)
};

enum class RopeLayout : uint8_t {
    None = 0,            // Zero-RoPE (nope)
    SplitHalfLow = 1,    // Dims [0, n_rot), pairs (i, i + n_rot / 2)
    InterleavedHigh = 2, // Dims [idx_dim - n_rot, idx_dim), pairs (off + 2*i, off + 2*i + 1)
};

enum class TailBiasMode : uint8_t {
    None = 0,             // No tail bias
    ForceLastPartial = 1, // Add finite tail_bias to trailing partial block
};

struct IndexerConfig {
    int idx_dim = 128;
    int idx_heads = 4;
    int block_stride = 4;     // 4 for pooled indexers; 1 or 16 (envelope page) for token indexers
    int n_rot = 64;
    int topk = 512;           // Target pools (unit-weight) or cells/tokens (weighted/token)
    float w_scale = 1.0f;     // Head-weight multiplier (e.g. 1/sqrt(idx_heads * idx_dim) or hscale)
    float eps = 1e-5f;
    float tail_bias = 1e9f;   // Finite boost forcing partial trailing block into top-k
    float prune_slack = 1e-4f;// Numerical slack for envelope upper-bound pruning
    WeightMode weight_mode = WeightMode::Unweighted;
    PoolMode pool_mode = PoolMode::MeanPool;
    RopeLayout rope_layout = RopeLayout::SplitHalfLow;
    TailBiasMode tail_bias_mode = TailBiasMode::ForceLastPartial;
    bool normalize_neg_zero_nan = true;
    bool append_own_group = false;
    bool split_d_accum = false;
};

// ---------------------------------------------------------------------------
// Config validation & portable scalar primitives
// ---------------------------------------------------------------------------

STRATA_SPARSE_IDX_HD bool config_valid(const IndexerConfig& cfg) {
    if (cfg.idx_dim <= 0 || cfg.idx_heads <= 0 || cfg.block_stride <= 0 || cfg.block_stride > kMaxPoolBlock) {
        return false;
    }
    if (cfg.topk < 0 || cfg.eps < 0.0f || cfg.prune_slack < 0.0f) {
        return false;
    }
    if (cfg.rope_layout != RopeLayout::None) {
        if (cfg.n_rot <= 0 || cfg.n_rot > cfg.idx_dim || (cfg.n_rot & 1) != 0) {
            return false;
        }
    }
    return true;
}

STRATA_SPARSE_IDX_HD float f32_add_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

STRATA_SPARSE_IDX_HD float f32_mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

STRATA_SPARSE_IDX_HD float f32_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

STRATA_SPARSE_IDX_HD float inv_sqrt_pos(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

STRATA_SPARSE_IDX_HD float relu(float x) {
    return (x > 0.0f) ? x : 0.0f;
}

STRATA_SPARSE_IDX_HD float max_f32(float a, float b) {
    return (a >= b) ? a : b;
}

STRATA_SPARSE_IDX_HD float min_f32(float a, float b) {
    return (a <= b) ? a : b;
}

STRATA_SPARSE_IDX_HD uint32_t float_to_bits(float x) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &x, sizeof(uint32_t));
    return u;
}

STRATA_SPARSE_IDX_HD float bits_to_float(uint32_t u) {
    float x = 0.0f;
    __builtin_memcpy(&x, &u, sizeof(float));
    return x;
}

STRATA_SPARSE_IDX_HD void sincos_f32(float angle, float& out_sin, float& out_cos) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    sincosf(angle, &out_sin, &out_cos);
#else
    out_sin = sinf(angle);
    out_cos = cosf(angle);
#endif
}

// ---------------------------------------------------------------------------
// Order-preserving float -> uint32 key & block-stride indexing helpers
// ---------------------------------------------------------------------------

// Maps IEEE-754 float32 scores into unsigned integers preserving total order.
// When normalize_neg_zero_nan is true:
//   - NaN maps to 0u (never beats any real score)
//   - -0.0f normalizes to +0.0f via (s + 0.0f)
// When false: raw bit-flip bijection (negative -> ~bits, non-negative -> bits ^ 0x80000000u).
STRATA_SPARSE_IDX_HD uint32_t score_to_order_key(float s, bool normalize_neg_zero_nan) {
    if (normalize_neg_zero_nan) {
        const float v = s + 0.0f;
        if (!(v == v)) {
            return 0u;
        }
        const uint32_t b = float_to_bits(v);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    const uint32_t b = float_to_bits(s);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// Higher score wins; exact ties break in favor of the lower token/block index.
STRATA_SPARSE_IDX_HD bool score_is_better(float s_a, int32_t idx_a, float s_b, int32_t idx_b) {
    if (s_a != s_b) {
        return s_a > s_b;
    }
    return idx_a < idx_b;
}

STRATA_SPARSE_IDX_HD uint32_t order_key_digit(uint32_t key, int shift) {
    return (key >> shift) & 0xFFu;
}

STRATA_SPARSE_IDX_HD bool order_key_prefix_match(uint32_t key, uint32_t prefix, int pass, int shift) {
    if (pass == 0) {
        return true;
    }
    const int upper_shift = shift + 8;
    return (key >> upper_shift) == (prefix >> upper_shift);
}

STRATA_SPARSE_IDX_HD int32_t pool_index(int32_t pos, int block_stride) {
    return pos / block_stride;
}

STRATA_SPARSE_IDX_HD int32_t block_token_start(int32_t block_idx, int block_stride) {
    return block_idx * block_stride;
}

// Returns number of live tokens covered by block_idx for cell-weighted selection:
//   - full blocks (block_idx < n_full_blocks) cover block_stride tokens
//   - trailing partial block (block_idx == n_full_blocks) covers n_tokens - n_full_blocks * block_stride
STRATA_SPARSE_IDX_HD int32_t block_token_weight(
    int32_t block_idx, int32_t n_full_blocks, int32_t n_tokens, int block_stride
) {
    if (block_idx < n_full_blocks) {
        return block_stride;
    }
    const int32_t rem = n_tokens - n_full_blocks * block_stride;
    return (rem > 0) ? rem : 0;
}

// Causal score mask: completed pools g < causal_pool_limit stay unchanged; others become -INFINITY.
STRATA_SPARSE_IDX_HD float apply_causal_pool_mask(float raw_score, int32_t pool_idx, int32_t causal_pool_limit) {
    return (pool_idx < causal_pool_limit) ? raw_score : -INFINITY;
}

// ---------------------------------------------------------------------------
// Pooling, weighted RMSNorm, and RoPE element helpers
// ---------------------------------------------------------------------------

// Mean-pools block_stride rows for element dim_idx using explicit rounded adds.
// For block_stride == 4, uses exact scale 0.25f to match graph-level SCALE bias 0.
STRATA_SPARSE_IDX_HD float pool_mean_elem(const float* const* rows, int block_stride, int dim_idx) {
    float sum = rows[0][dim_idx];
    for (int j = 1; j < block_stride; ++j) {
        sum = f32_add_rn(sum, rows[j][dim_idx]);
    }
    const float inv_r = (block_stride == 4) ? 0.25f : (1.0f / static_cast<float>(block_stride));
    return f32_fma(inv_r, sum, 0.0f);
}

// Softmax-gated pooling for one dimension across block_stride rows:
//   w_j = softmax_j(gates[j * stride_row + dim_idx] + (ape ? ape[j * stride_row + dim_idx] : 0))
//   out = sum_j w_j * values[j * stride_row + dim_idx]
STRATA_SPARSE_IDX_HD float pool_softmax_gated_elem(
    const float* values,
    const float* gates,
    const float* ape,
    int stride_row,
    int block_stride,
    int dim_idx
) {
    float logits[kMaxPoolBlock];
    float mx = -3.0e38f;
    for (int j = 0; j < block_stride; ++j) {
        const int off = j * stride_row + dim_idx;
        float lj = gates[off];
        if (ape != nullptr) {
            lj += ape[off];
        }
        logits[j] = lj;
        mx = max_f32(mx, lj);
    }
    float denom = 0.0f;
    for (int j = 0; j < block_stride; ++j) {
        logits[j] = expf(logits[j] - mx);
        denom += logits[j];
    }
    float acc = 0.0f;
    for (int j = 0; j < block_stride; ++j) {
        const float w = logits[j] / denom;
        acc += w * values[j * stride_row + dim_idx];
    }
    return acc;
}

STRATA_SPARSE_IDX_HD float rmsnorm_scale(float sumsq, int idx_dim, float eps) {
    return inv_sqrt_pos(sumsq / static_cast<float>(idx_dim) + eps);
}

STRATA_SPARSE_IDX_HD float rmsnorm_elem(float val, float inv_rms, float gamma) {
    return val * inv_rms * gamma;
}

STRATA_SPARSE_IDX_HD float rope_inv_freq(float theta_base, int pair_idx, int n_rot) {
    return 1.0f / powf(theta_base, static_cast<float>(2 * pair_idx) / static_cast<float>(n_rot));
}

STRATA_SPARSE_IDX_HD void rope_rotate_pair(float x0, float x1, float angle, float& out0, float& out1) {
    float sn = 0.0f;
    float cs = 0.0f;
    sincos_f32(angle, sn, cs);
    out0 = x0 * cs - x1 * sn;
    out1 = x0 * sn + x1 * cs;
}

// Applies configured RoPE layout for a single dimension dim_idx of vector vec[0..idx_dim-1].
STRATA_SPARSE_IDX_HD float apply_rope_elem(
    const float* vec, int dim_idx, int32_t pos, float theta_base, const IndexerConfig& cfg
) {
    if (cfg.rope_layout == RopeLayout::None) {
        return vec[dim_idx];
    }
    if (cfg.rope_layout == RopeLayout::SplitHalfLow) {
        if (dim_idx >= cfg.n_rot) {
            return vec[dim_idx];
        }
        const int half_rot = cfg.n_rot / 2;
        const int pair = (dim_idx < half_rot) ? dim_idx : (dim_idx - half_rot);
        const float angle = static_cast<float>(pos) * rope_inv_freq(theta_base, pair, cfg.n_rot);
        float o0 = 0.0f;
        float o1 = 0.0f;
        rope_rotate_pair(vec[pair], vec[pair + half_rot], angle, o0, o1);
        return (dim_idx < half_rot) ? o0 : o1;
    }
    // RopeLayout::InterleavedHigh: dims [idx_dim - n_rot, idx_dim)
    const int off = cfg.idx_dim - cfg.n_rot;
    if (dim_idx < off) {
        return vec[dim_idx];
    }
    const int local = dim_idx - off;
    const int pair = local >> 1;
    const float angle = static_cast<float>(pos) * rope_inv_freq(theta_base, pair, cfg.n_rot);
    float o0 = 0.0f;
    float o1 = 0.0f;
    rope_rotate_pair(vec[off + 2 * pair], vec[off + 2 * pair + 1], angle, o0, o1);
    return (local & 1) ? o1 : o0;
}

// ---------------------------------------------------------------------------
// Score projection & ReLU-weighted dot + bounding-envelope upper bound
// ---------------------------------------------------------------------------

STRATA_SPARSE_IDX_HD float dot_f32(const float* q, const float* k, int idx_dim, bool split_d) {
    if (split_d) {
        const int half_d = idx_dim / 2;
        float d0 = 0.0f;
        float d1 = 0.0f;
        for (int d = 0; d < half_d; ++d) {
            d0 += q[d] * k[d];
        }
        for (int d = half_d; d < idx_dim; ++d) {
            d1 += q[d] * k[d];
        }
        return d0 + d1;
    }
    float acc = 0.0f;
    for (int d = 0; d < idx_dim; ++d) {
        acc += q[d] * k[d];
    }
    return acc;
}

STRATA_SPARSE_IDX_HD float relu_dot_head_f32(const float* q_h, const float* k, int idx_dim, bool split_d) {
    return relu(dot_f32(q_h, k, idx_dim, split_d));
}

// Computes:
//   WeightMode::Unweighted -> sum_h relu(q_h . k)
//   WeightMode::Weighted   -> sum_h (w_h * w_scale) * relu(q_h . k)
// q_heads layout: [idx_heads][idx_dim]; w_heads layout: [idx_heads] (may be null when Unweighted).
STRATA_SPARSE_IDX_HD float relu_weighted_score_f32(
    const float* q_heads, const float* w_heads, const float* k, const IndexerConfig& cfg
) {
    float total = 0.0f;
    for (int h = 0; h < cfg.idx_heads; ++h) {
        const float* qh = q_heads + h * cfg.idx_dim;
        const float r = relu_dot_head_f32(qh, k, cfg.idx_dim, cfg.split_d_accum);
        if (cfg.weight_mode == WeightMode::Weighted) {
            const float wh = w_heads[h] * cfg.w_scale;
            total = f32_fma(wh, r, total);
        } else {
            total = f32_add_rn(total, r);
        }
    }
    return total;
}

STRATA_SPARSE_IDX_HD float relu_weighted_score_with_bias_f32(
    const float* q_heads,
    const float* w_heads,
    const float* k,
    float extra_bias,
    bool is_partial_tail,
    const IndexerConfig& cfg
) {
    float s = relu_weighted_score_f32(q_heads, w_heads, k, cfg);
    if (extra_bias != 0.0f) {
        s = f32_add_rn(s, extra_bias);
    }
    if (cfg.tail_bias_mode == TailBiasMode::ForceLastPartial && is_partial_tail) {
        s = f32_add_rn(s, cfg.tail_bias);
    }
    return s;
}

// Exact upper bound of sum_h wh * relu(q_h . k) over all k in [env_min, env_max]^idx_dim.
// Handles both positive and negative head weights (wh = w_heads[h] * w_scale).
STRATA_SPARSE_IDX_HD float envelope_block_upper_bound_f32(
    const float* q_heads,
    const float* w_heads,
    const float* env_min,
    const float* env_max,
    const IndexerConfig& cfg
) {
    float ub = 0.0f;
    for (int h = 0; h < cfg.idx_heads; ++h) {
        const float* qh = q_heads + h * cfg.idx_dim;
        const float wh = (cfg.weight_mode == WeightMode::Weighted) ? (w_heads[h] * cfg.w_scale) : 1.0f;
        float dot_b = 0.0f;
        if (wh >= 0.0f) {
            if (cfg.split_d_accum) {
                const int half_d = cfg.idx_dim / 2;
                float d0 = 0.0f;
                float d1 = 0.0f;
                for (int d = 0; d < half_d; ++d) {
                    d0 += max_f32(qh[d] * env_min[d], qh[d] * env_max[d]);
                }
                for (int d = half_d; d < cfg.idx_dim; ++d) {
                    d1 += max_f32(qh[d] * env_min[d], qh[d] * env_max[d]);
                }
                dot_b = d0 + d1;
            } else {
                for (int d = 0; d < cfg.idx_dim; ++d) {
                    dot_b += max_f32(qh[d] * env_min[d], qh[d] * env_max[d]);
                }
            }
        } else {
            for (int d = 0; d < cfg.idx_dim; ++d) {
                dot_b += min_f32(qh[d] * env_min[d], qh[d] * env_max[d]);
            }
        }
        ub += wh * relu(dot_b);
    }
    return ub;
}

STRATA_SPARSE_IDX_HD bool should_prune_block_ub(
    float block_ub, float kth_score, int32_t heap_size, int32_t topk, float prune_slack
) {
    return heap_size >= topk && (block_ub + prune_slack) < kth_score;
}

// ---------------------------------------------------------------------------
// 4-pass 8-bit MSB radix threshold select & deterministic block-stride emit
// ---------------------------------------------------------------------------

// Finds the largest order key thr such that total weight of blocks with key >= thr is >= k_target.
// Caller supplies hist_256 (256-int scratch buffer: e.g. __shared__ int[256] on GPU or stack on host)
// so this helper never allocates a hidden 1 KiB local-memory frame in device code.
STRATA_SPARSE_IDX_HD uint32_t radix_select_threshold(
    const float* scores,
    int32_t n_blocks,
    int32_t k_target,
    bool weighted_cells,
    int32_t n_full_blocks,
    int32_t n_tokens,
    int block_stride,
    bool normalize_neg_zero_nan,
    int* hist_256,
    int32_t* out_n_gt
) {
    uint32_t prefix = 0u;
    int32_t need = k_target;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = 0; i < 256; ++i) {
            hist_256[i] = 0;
        }
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int32_t w = weighted_cells ? block_token_weight(b, n_full_blocks, n_tokens, block_stride) : 1;
            if (w <= 0) {
                continue;
            }
            const uint32_t k = score_to_order_key(scores[b], normalize_neg_zero_nan);
            if (order_key_prefix_match(k, prefix, pass, shift)) {
                hist_256[order_key_digit(k, shift)] += w;
            }
        }
        int32_t acc = 0;
        int d = 255;
        for (; d > 0; --d) {
            if (acc + hist_256[d] >= need) {
                break;
            }
            acc += hist_256[d];
        }
        need -= acc;
        prefix |= (static_cast<uint32_t>(d) << shift);
    }
    if (out_n_gt != nullptr) {
        int32_t n_gt = 0;
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int32_t w = weighted_cells ? block_token_weight(b, n_full_blocks, n_tokens, block_stride) : 1;
            if (w <= 0) {
                continue;
            }
            const uint32_t k = score_to_order_key(scores[b], normalize_neg_zero_nan);
            if (k > prefix) {
                n_gt += w;
            }
        }
        *out_n_gt = n_gt;
    }
    return prefix;
}

// Deterministic block-stride top-k selection (single-thread / host reference):
//   - weighted_cells == true:  k_target counts live tokens (cells); emits blocks > thr plus
//     first eq_budget cells == thr in ascending block order, expanding each block to token ids.
//   - weighted_cells == false: k_target counts pools (groups); emits all pools > thr in ascending
//     order, then first (k_target - n_gt) pools == thr in ascending order, expanding each pool
//     to block_stride token ids. If cfg.append_own_group is true, appends [n_full_blocks*R, n_tokens).
// Returns number of token indices written to out_tokens (bounded by out_cap).
STRATA_SPARSE_IDX_HD int32_t select_topk_blocks_exact(
    const float* scores,
    int32_t n_tokens,
    int32_t k_target,
    bool weighted_cells,
    const IndexerConfig& cfg,
    int* hist_256,
    int32_t* out_tokens,
    int32_t out_cap
) {
    if (n_tokens <= 0 || out_cap <= 0) {
        return 0;
    }
    const int R = cfg.block_stride;
    const int32_t n_full = n_tokens / R;
    const int32_t n_blocks = weighted_cells ? (n_full + ((n_tokens % R) != 0 ? 1 : 0)) : n_full;
    const int32_t total_w = weighted_cells ? n_tokens : n_full;

    // Bypass radix select when all available blocks/tokens fit in budget.
    if (total_w <= k_target) {
        const int32_t emit_n = (n_tokens < out_cap) ? n_tokens : out_cap;
        for (int32_t i = 0; i < emit_n; ++i) {
            out_tokens[i] = i;
        }
        return emit_n;
    }

    int32_t n_gt = 0;
    const uint32_t thr = radix_select_threshold(
        scores, n_blocks, k_target, weighted_cells, n_full, n_tokens, R, cfg.normalize_neg_zero_nan, hist_256, &n_gt
    );
    int32_t eq_budget = k_target - n_gt;
    if (eq_budget < 0) {
        eq_budget = 0;
    }

    int32_t out_n = 0;
    // Pass 1: emit all blocks strictly above threshold in ascending block order.
    for (int32_t b = 0; b < n_blocks && out_n < out_cap; ++b) {
        const int32_t w = weighted_cells ? block_token_weight(b, n_full, n_tokens, R) : R;
        if (w <= 0) {
            continue;
        }
        const uint32_t k = score_to_order_key(scores[b], cfg.normalize_neg_zero_nan);
        if (k > thr) {
            const int32_t base = block_token_start(b, R);
            for (int32_t j = 0; j < w && out_n < out_cap; ++j) {
                out_tokens[out_n++] = base + j;
            }
        }
    }
    // Pass 2: emit first eq_budget tied cells/pools in ascending block order.
    for (int32_t b = 0; b < n_blocks && eq_budget > 0 && out_n < out_cap; ++b) {
        const int32_t live = weighted_cells ? block_token_weight(b, n_full, n_tokens, R) : 1;
        if (live <= 0) {
            continue;
        }
        const uint32_t k = score_to_order_key(scores[b], cfg.normalize_neg_zero_nan);
        if (k == thr) {
            const int32_t take = (live < eq_budget) ? live : eq_budget;
            eq_budget -= take;
            const int32_t emit_w = weighted_cells ? take : R;
            const int32_t base = block_token_start(b, R);
            for (int32_t j = 0; j < emit_w && out_n < out_cap; ++j) {
                out_tokens[out_n++] = base + j;
            }
        }
    }
    // Optional trailing partial own-group tokens [n_full * R, n_tokens).
    if (!weighted_cells && cfg.append_own_group) {
        const int32_t own_base = n_full * R;
        for (int32_t pos = own_base; pos < n_tokens && out_n < out_cap; ++pos) {
            out_tokens[out_n++] = pos;
        }
    }
    return out_n;
}

} // namespace strata::primitives::sparse_indexer
