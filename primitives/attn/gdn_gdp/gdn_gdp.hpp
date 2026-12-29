// primitives/attn/gdn_gdp/gdn_gdp.hpp - Canonical header-only GDN / GDP (Gated DeltaNet & DeltaProduct) primitive.
//
// Shared header-only helpers in namespace strata::primitives::gdn_gdp:
//   - Zero STL / heap dependencies (no <cstring>, <vector>, <string>, <algorithm>, malloc/new; uses __builtin_memcpy)
//   - Zero -fgpu-rdc requirement (all helpers __host__ __device__ __forceinline__ under CUDA/HIP)
//   - Compiles cleanly under plain host g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror and HIP/CUDA
//   - Captures every real cross-family diff in a small POD GdnGdpConfig (zero model-name branches):
//       1. householder_p = 1 (GDN rank-1 delta rule) vs P >= 2 (GDP Householder P=3 delta product)
//       2. StateLayout::S_Hv_S ((S, h_v, S), j fastest) vs StateLayout::H_Dv_Dk ([H, Dv, Dk], dk fastest)
//       3. Head pairing: h_q = h_k_idx = h % h_k (GDN GQA/MVA modulo) vs direct 1:1 (GDP)
//       4. HhLayout::HhInner ([t, h, p, d]) vs HhLayout::HhOuter ([t, p, h, d])
//       5. AParamMode::RawNegative (ssm_a < 0) vs LogNegExp (-exp(A_log)) vs PrebakedNegExp (cached -exp(A_log))
//       6. Decay clamp: optional lower bound on log-decay (g_log = max(neg_exp_a * softplus(a + dt), lb))
//       7. DecayOrder::PreContract (s *= g; sk = s . k) vs FusedPostContract (kv = s . k; s = g*s + k*d)
//       8. NormMode::SumEps (1/sqrt(sum+eps), FP32 or FP64) vs MeanEpsScaled (rsqrt(mean+eps/S) * q_scale)
//       9. OutScaleMode::None vs InvSqrtState (multiply readout by 1/sqrt(Dk))
//      10. OutGateAct::Sigmoid vs SiLU, and OutNormOpOrder::NormGammaGate vs GateThenNormGamma
//      11. Optional 4-tap causal conv1d zero-bias add boundary, post-conv SiLU, and tree-tap history indexing
#pragma once

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__forceinline__)
#define STRATA_GDN_HD __host__ __device__ __forceinline__
#define STRATA_GDN_D  __device__ __forceinline__
#else
#define STRATA_GDN_HD __host__ __device__ __attribute__((always_inline)) inline
#define STRATA_GDN_D  __device__ __attribute__((always_inline)) inline
#endif
#else
#define STRATA_GDN_HD inline
#define STRATA_GDN_D  inline
#endif

namespace strata::primitives::gdn_gdp {

static constexpr int kMaxConvTaps = 8;
static constexpr int kMaxHouseholder = 8;
static constexpr int kMaxChunkTokens = 32;

enum class StateLayout : uint8_t {
    S_Hv_S = 0,  // (Dk, h_v, Dv) with j (Dv) fastest; standard GDN layout where Dk == Dv == S
    H_Dv_Dk = 1, // (h_v, Dv, Dk) with dk fastest; standard GDP layout
};

enum class HhLayout : uint8_t {
    HhInner = 0, // [t, h, p, d]
    HhOuter = 1, // [t, p, h, d]
};

enum class AParamMode : uint8_t {
    RawNegative = 0,    // ssm_a[h] is already the negative decay multiplier
    LogNegExp = 1,      // A_log[h] -> -expf(A_log[h])
    PrebakedNegExp = 2, // A_log[h] already stores prebaked -expf(A_log[h])
};

enum class NormMode : uint8_t {
    SumEps = 0,        // inv = 1 / sqrt(sum(x^2) + eps)
    MeanEpsScaled = 1, // inv = 1 / sqrt(sum(x^2)/N + eps/N); then optional separate q_scale boundary
};

enum class DecayOrder : uint8_t {
    PreContract = 0,       // s = s * g; sk = dot(s, k); d = (v - sk) * b; s += k * d
    FusedPostContract = 1, // kv = dot(s, k); d = (v - g * kv) * b; s = fmaf(g, s, k * d)
};

enum class OutScaleMode : uint8_t {
    None = 0,         // Readout unscaled (or q was already scaled by 1/sqrt(Dk) in L2 norm)
    InvSqrtState = 1, // Multiply readout by 1 / sqrt(Dk)
};

enum class OutGateAct : uint8_t {
    Sigmoid = 0, // sigmoid(z)
    SiLU = 1,    // z * sigmoid(z)
};

enum class OutNormOpOrder : uint8_t {
    NormGammaGate = 0,     // (o * inv_rms) * gamma * act(z)   (RMS over o)
    GateThenNormGamma = 1, // g = o * act(z); (g * inv_rms) * gamma  (RMS over g)
};

struct GdnGdpConfig {
    int dk = 128;
    int dv = 128;
    int h_k = 16;
    int h_v = 48;
    int d_conv = 4;
    int householder_p = 1;
    float norm_eps = 1e-6f;
    float out_norm_eps = 1e-5f;
    float decay_lower_bound = -1e30f;
    bool has_decay_clamp = false;
    bool conv_apply_silu = true;
    bool conv_zero_bias_rn = false;
    bool q_scale_in_l2_norm = false;
    bool norm_accum_f64 = false;
    bool out_norm_accum_f64 = false;
    bool preserve_rmsnorm_scale_boundary = false;
    bool beta_safe_clamp = false;
    StateLayout state_layout = StateLayout::S_Hv_S;
    HhLayout hh_layout = HhLayout::HhInner;
    AParamMode a_param_mode = AParamMode::RawNegative;
    NormMode qk_norm_mode = NormMode::SumEps;
    DecayOrder decay_order = DecayOrder::FusedPostContract;
    OutScaleMode out_scale_mode = OutScaleMode::InvSqrtState;
    OutGateAct out_gate_act = OutGateAct::Sigmoid;
    OutNormOpOrder out_norm_order = OutNormOpOrder::NormGammaGate;
};

// ---------------------------------------------------------------------------
// Config helpers & factory presets (pure math profiles, no model names)
// ---------------------------------------------------------------------------

STRATA_GDN_HD bool config_valid(const GdnGdpConfig& cfg) {
    if (cfg.dk <= 0 || cfg.dv <= 0 || cfg.h_k <= 0 || cfg.h_v <= 0) {
        return false;
    }
    if ((cfg.h_v % cfg.h_k) != 0) {
        return false;
    }
    if (cfg.d_conv < 1 || cfg.d_conv > kMaxConvTaps) {
        return false;
    }
    if (cfg.householder_p < 1 || cfg.householder_p > kMaxHouseholder) {
        return false;
    }
    if (cfg.householder_p > 1 && cfg.h_k != cfg.h_v) {
        return false;
    }
    if (cfg.norm_eps < 0.0f || cfg.out_norm_eps < 0.0f) {
        return false;
    }
    if (cfg.state_layout == StateLayout::S_Hv_S && cfg.dk != cfg.dv) {
        return false;
    }
    return true;
}

STRATA_GDN_HD GdnGdpConfig make_gdn_config(
    int state_size, int h_k, int h_v, float norm_eps, float out_norm_eps, OutGateAct gate_act
) {
    GdnGdpConfig c{};
    c.dk = state_size;
    c.dv = state_size;
    c.h_k = h_k;
    c.h_v = h_v;
    c.d_conv = 4;
    c.householder_p = 1;
    c.norm_eps = norm_eps;
    c.out_norm_eps = out_norm_eps;
    c.conv_apply_silu = true;
    c.conv_zero_bias_rn = false;
    c.q_scale_in_l2_norm = false;
    c.state_layout = StateLayout::S_Hv_S;
    c.a_param_mode = AParamMode::RawNegative;
    c.qk_norm_mode = NormMode::SumEps;
    c.decay_order = DecayOrder::FusedPostContract;
    c.out_scale_mode = OutScaleMode::InvSqrtState;
    c.out_gate_act = gate_act;
    c.out_norm_order = OutNormOpOrder::NormGammaGate;
    return c;
}

STRATA_GDN_HD GdnGdpConfig make_gdp_config(
    int dk, int dv, int heads, int householder_p, float norm_eps, float out_norm_eps,
    float decay_lower_bound, bool has_decay_clamp, bool prebaked_neg_exp_a, HhLayout hh_layout
) {
    GdnGdpConfig c{};
    c.dk = dk;
    c.dv = dv;
    c.h_k = heads;
    c.h_v = heads;
    c.d_conv = 4;
    c.householder_p = householder_p;
    c.norm_eps = norm_eps;
    c.out_norm_eps = out_norm_eps;
    c.decay_lower_bound = decay_lower_bound;
    c.has_decay_clamp = has_decay_clamp;
    c.conv_apply_silu = true;
    c.q_scale_in_l2_norm = true;
    c.state_layout = StateLayout::H_Dv_Dk;
    c.hh_layout = hh_layout;
    c.a_param_mode = prebaked_neg_exp_a ? AParamMode::PrebakedNegExp : AParamMode::LogNegExp;
    c.qk_norm_mode = NormMode::SumEps;
    c.decay_order = DecayOrder::PreContract;
    c.out_scale_mode = OutScaleMode::None;
    c.out_gate_act = OutGateAct::SiLU;
    c.out_norm_order = OutNormOpOrder::GateThenNormGamma;
    return c;
}

// ---------------------------------------------------------------------------
// Portable scalar arithmetic & bit-exact BF16 helpers
// ---------------------------------------------------------------------------

STRATA_GDN_HD float f32_add_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

STRATA_GDN_HD float f32_mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

STRATA_GDN_HD float f32_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

STRATA_GDN_HD float inv_sqrt_pos(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

STRATA_GDN_HD float max_f32(float a, float b) {
    return (a >= b) ? a : b;
}

STRATA_GDN_HD uint32_t f32_to_bits(float x) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &x, sizeof(uint32_t));
    return u;
}

STRATA_GDN_HD float bits_to_f32(uint32_t u) {
    float x = 0.0f;
    __builtin_memcpy(&x, &u, sizeof(float));
    return x;
}

STRATA_GDN_HD bool f32_isnan_bits(float x) {
    return (f32_to_bits(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

STRATA_GDN_HD bool f32_isfinite_bits(float x) {
    return (f32_to_bits(x) & 0x7F800000u) != 0x7F800000u;
}

STRATA_GDN_HD float bf16_bits_to_f32(uint16_t raw) {
    return bits_to_f32(static_cast<uint32_t>(raw) << 16);
}

STRATA_GDN_HD uint16_t f32_to_bf16_bits_rn(float x) {
    const uint32_t i = f32_to_bits(x);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((i >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((i >> 16) & 1u);
    return static_cast<uint16_t>((i + bias) >> 16);
}

STRATA_GDN_HD float bf16_round(float x) {
    return bf16_bits_to_f32(f32_to_bf16_bits_rn(x));
}

// ---------------------------------------------------------------------------
// Activations, gate log-decay, and beta helpers
// ---------------------------------------------------------------------------

STRATA_GDN_HD float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

STRATA_GDN_HD float safe_sigmoid_f32(float x) {
    if (f32_isnan_bits(x)) return 0.0f;
    if (!f32_isfinite_bits(x)) return (f32_to_bits(x) & 0x80000000u) ? 0.0f : 1.0f;
    if (x <= -88.0f) return 0.0f;
    if (x >= 88.0f) return 1.0f;
    const float s = sigmoid_f32(x);
    return f32_isfinite_bits(s) ? s : 0.0f;
}

STRATA_GDN_HD float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Overflow-safe softplus matching ggml / GDN / GDP: log1p(exp(x)) for x <= 20, else x.
STRATA_GDN_HD float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

STRATA_GDN_HD float apply_out_gate_act(float z, OutGateAct act) {
    return (act == OutGateAct::SiLU) ? silu_f32(z) : sigmoid_f32(z);
}

STRATA_GDN_HD float compute_beta(float beta_raw, bool safe_clamp) {
    return safe_clamp ? safe_sigmoid_f32(beta_raw) : sigmoid_f32(beta_raw);
}

STRATA_GDN_HD float resolve_neg_exp_a(float a_param, AParamMode mode) {
    if (mode == AParamMode::LogNegExp) {
        return -expf(a_param);
    }
    return a_param;
}

STRATA_GDN_HD float compute_gate_log(
    float alpha, float dt_bias, float a_param, const GdnGdpConfig& cfg
) {
    const float v = f32_add_rn(alpha, dt_bias);
    const float sp = softplus_f32(v);
    const float mult = resolve_neg_exp_a(a_param, cfg.a_param_mode);
    const float g_log = sp * mult;
    return cfg.has_decay_clamp ? max_f32(g_log, cfg.decay_lower_bound) : g_log;
}

STRATA_GDN_HD float compute_decay_factor(
    float alpha, float dt_bias, float a_param, const GdnGdpConfig& cfg
) {
    return expf(compute_gate_log(alpha, dt_bias, a_param, cfg));
}

// ---------------------------------------------------------------------------
// Head pairing & state/Householder indexing
// ---------------------------------------------------------------------------

STRATA_GDN_HD int qk_head_index(int v_head, int h_k) {
    return v_head % h_k;
}

STRATA_GDN_HD int64_t state_offset_gdn(int row_i, int head_h, int col_j, int h_v, int state_s) {
    return (static_cast<int64_t>(row_i) * h_v + head_h) * state_s + col_j;
}

STRATA_GDN_HD int64_t state_offset_gdp(int head_h, int row_v, int col_k, int dv, int dk) {
    return (static_cast<int64_t>(head_h) * dv + row_v) * dk + col_k;
}

STRATA_GDN_HD int64_t hh_step_index(int tok_t, int head_h, int step_p, int n_heads, int n_hh, HhLayout layout) {
    if (layout == HhLayout::HhOuter) {
        return (static_cast<int64_t>(tok_t) * n_hh + step_p) * n_heads + head_h;
    }
    return (static_cast<int64_t>(tok_t) * n_heads + head_h) * n_hh + step_p;
}

// ---------------------------------------------------------------------------
// Causal depthwise Conv1D (history holds d_conv - 1 oldest rows; tap d_conv - 1 is newest x)
// ---------------------------------------------------------------------------

STRATA_GDN_HD float conv_step_elem(
    const float* hist_row, float x_val, const float* w_row, int d_conv,
    bool zero_bias_rn, bool apply_silu
) {
    float acc = 0.0f;
    for (int tap = 0; tap < d_conv - 1; ++tap) {
        acc += hist_row[tap] * w_row[tap];
    }
    acc += x_val * w_row[d_conv - 1];
    if (zero_bias_rn) {
        acc = f32_add_rn(acc, 0.0f);
    }
    return apply_silu ? silu_f32(acc) : acc;
}

// Tree/branch causal conv1d using tap indices: tap < 0 reads hist[hist_len + tap],
// tap >= 0 reads proj_all[tap * proj_stride + channel].
STRATA_GDN_HD float conv_step_taps_elem(
    const float* hist_row, const float* proj_all, int64_t proj_stride, int channel,
    const int8_t* taps_row, const float* w_row, int d_conv, bool apply_silu
) {
    const int hist_len = d_conv - 1;
    float acc = 0.0f;
    for (int j = 0; j < d_conv; ++j) {
        const int8_t tap = taps_row[j];
        float xv = 0.0f;
        if (tap < 0) {
            const int hi = hist_len + static_cast<int>(tap);
            if (hist_row != nullptr && hi >= 0 && hi < hist_len) {
                xv = hist_row[hi];
            }
        } else {
            xv = proj_all[static_cast<int64_t>(tap) * proj_stride + channel];
        }
        acc += w_row[j] * xv;
    }
    return apply_silu ? silu_f32(acc) : acc;
}

STRATA_GDN_HD void conv_update_history_row(float* hist_row, float x_val, int d_conv) {
    if (d_conv <= 1) {
        return;
    }
    for (int tap = 0; tap < d_conv - 2; ++tap) {
        hist_row[tap] = hist_row[tap + 1];
    }
    hist_row[d_conv - 2] = x_val;
}

// ---------------------------------------------------------------------------
// L2 normalization (FP32 or FP64 accumulation; SumEps vs MeanEpsScaled)
// ---------------------------------------------------------------------------

STRATA_GDN_HD float l2_norm_inv_f32(float sumsq, int cols, float eps, NormMode mode) {
    if (mode == NormMode::MeanEpsScaled) {
        const float n = static_cast<float>(cols);
        return inv_sqrt_pos(sumsq / n + eps / n);
    }
    return inv_sqrt_pos(sumsq + eps);
}

STRATA_GDN_HD float l2_norm_inv_f64(double sumsq, int cols, float eps, NormMode mode) {
    if (mode == NormMode::MeanEpsScaled) {
        const double n = static_cast<double>(cols);
        return static_cast<float>(1.0 / sqrt(sumsq / n + static_cast<double>(eps) / n));
    }
    return static_cast<float>(1.0 / sqrt(sumsq + static_cast<double>(eps)));
}

STRATA_GDN_HD void l2_norm_row(
    const float* in_row, float* out_row, int cols, float eps,
    NormMode mode, bool accum_f64, float post_scale, bool preserve_scale_boundary
) {
    float inv = 1.0f;
    if (accum_f64) {
        double acc = 0.0;
        for (int i = 0; i < cols; ++i) {
            const double v = static_cast<double>(in_row[i]);
            acc += v * v;
        }
        inv = l2_norm_inv_f64(acc, cols, eps, mode);
    } else {
        float acc = 0.0f;
        for (int i = 0; i < cols; ++i) {
            acc += in_row[i] * in_row[i];
        }
        inv = l2_norm_inv_f32(acc, cols, eps, mode);
    }
    if (preserve_scale_boundary) {
        for (int i = 0; i < cols; ++i) {
            const float normalized = f32_mul_rn(inv, in_row[i]);
            out_row[i] = f32_fma(normalized, post_scale, 0.0f);
        }
    } else {
        const float eff = inv * post_scale;
        for (int i = 0; i < cols; ++i) {
            out_row[i] = in_row[i] * eff;
        }
    }
}

// ---------------------------------------------------------------------------
// Delta-rule scalar & register micro-kernels (zero-spill GPU building blocks)
// ---------------------------------------------------------------------------

STRATA_GDN_HD float delta_update_scalar(float v_val, float decay_val, float pred_sk, float beta_val, bool decayed_before) {
    const float eff_pred = decayed_before ? pred_sk : (decay_val * pred_sk);
    return (v_val - eff_pred) * beta_val;
}

STRATA_GDN_HD float state_rank1_update_elem(
    float s_old, float decay_val, float k_val, float delta_val, bool decayed_before
) {
    if (decayed_before) {
        return f32_fma(k_val, delta_val, s_old);
    }
    return f32_fma(decay_val, s_old, k_val * delta_val);
}

// Single (h, j) column GDN step on layout (S, h_v, S) with zero stack arrays.
// Safe for direct device execution (1 thread per column) or host reference.
STRATA_GDN_HD float gdn_column_step(
    float* state, const float* q_row, const float* k_row,
    float v_hj, float decay_val, float beta_val,
    int head_h, int col_j, int h_v, int state_s,
    DecayOrder decay_order, OutScaleMode out_scale_mode
) {
    float* col = state + static_cast<int64_t>(head_h) * state_s + col_j;
    const int64_t stride = static_cast<int64_t>(h_v) * state_s;
    const bool pre = (decay_order == DecayOrder::PreContract);

    float sk = 0.0f;
    for (int i = 0; i < state_s; ++i) {
        float s = col[static_cast<int64_t>(i) * stride];
        if (pre) {
            s = s * decay_val;
            col[static_cast<int64_t>(i) * stride] = s;
        }
        sk = f32_fma(s, k_row[i], sk);
    }

    const float delta = delta_update_scalar(v_hj, decay_val, sk, beta_val, pre);
    float dot = 0.0f;
    for (int i = 0; i < state_s; ++i) {
        const int64_t off = static_cast<int64_t>(i) * stride;
        const float s_new = state_rank1_update_elem(col[off], decay_val, k_row[i], delta, pre);
        col[off] = s_new;
        dot = f32_fma(s_new, q_row[i], dot);
    }
    return (out_scale_mode == OutScaleMode::InvSqrtState)
        ? (dot * inv_sqrt_pos(static_cast<float>(state_s)))
        : dot;
}

// Single (h, dv_row) GDP Householder-P step updating state row state_row[0..dk-1] in place.
// Works for P = 1 (GDN rank-1) and P > 1 (GDP Householder P=3) with zero hidden allocations.
STRATA_GDN_HD float gdp_row_step(
    float* state_row, const float* q_row, const float* k_steps, const float* v_steps,
    const float* beta_steps, float decay_val,
    int dk, int dv, int row_v, int householder_p,
    int64_t k_step_stride, int64_t v_step_stride, int64_t beta_step_stride,
    OutScaleMode out_scale_mode
) {
    for (int c = 0; c < dk; ++c) {
        state_row[c] *= decay_val;
    }
    for (int p = 0; p < householder_p; ++p) {
        const float* kp = k_steps + static_cast<int64_t>(p) * k_step_stride;
        const float vp = v_steps[static_cast<int64_t>(p) * v_step_stride + row_v];
        const float bp = beta_steps[static_cast<int64_t>(p) * beta_step_stride];
        float pred = 0.0f;
        for (int c = 0; c < dk; ++c) {
            pred = f32_fma(state_row[c], kp[c], pred);
        }
        const float delta = (vp - pred) * bp;
        for (int c = 0; c < dk; ++c) {
            state_row[c] = f32_fma(delta, kp[c], state_row[c]);
        }
    }
    (void)dv;
    float acc = 0.0f;
    for (int c = 0; c < dk; ++c) {
        acc = f32_fma(state_row[c], q_row[c], acc);
    }
    return (out_scale_mode == OutScaleMode::InvSqrtState)
        ? (acc * inv_sqrt_pos(static_cast<float>(dk)))
        : acc;
}

// Builds chunk-level cumulative decay tables for Gram-coupled prompt scans (chunk_t <= kMaxChunkTokens):
//   gp_out[t] = prod_{b=0..t} g_step[b]  (decay from chunk start to token t)
//   ge_out[t] = prod_{b=t+1..chunk_t-1} g_step[b]  (decay from token t to chunk end)
//   gr_out[t * stride_r + b] = prod_{m=b+1..t} g_step[m] for 0 <= b <= t (1 on diagonal)
STRATA_GDN_HD void gdp_chunk_decay_matrix(
    const float* g_step, int chunk_t, int stride_r,
    float* gp_out, float* ge_out, float* gr_out
) {
    for (int t = 0; t < chunk_t; ++t) {
        float f = 1.0f;
        for (int b = t; b >= 0; --b) {
            gr_out[t * stride_r + b] = f;
            f *= g_step[b];
        }
        gp_out[t] = f;
    }
    for (int t = 0; t < chunk_t; ++t) {
        ge_out[t] = gr_out[(chunk_t - 1) * stride_r + t];
    }
}

// ---------------------------------------------------------------------------
// Gated output RMSNorm (both GDN NormGammaGate and GDP GateThenNormGamma)
// ---------------------------------------------------------------------------

STRATA_GDN_HD void out_norm_gated_row_f32(
    const float* o_row, const float* z_row, const float* gamma_row, float* y_row,
    int dv, float eps, OutGateAct gate_act, OutNormOpOrder order
) {
    if (order == OutNormOpOrder::GateThenNormGamma) {
        float sumsq = 0.0f;
        for (int i = 0; i < dv; ++i) {
            const float g = o_row[i] * apply_out_gate_act(z_row[i], gate_act);
            y_row[i] = g;
            sumsq += g * g;
        }
        const float inv = inv_sqrt_pos(sumsq / static_cast<float>(dv) + eps);
        for (int i = 0; i < dv; ++i) {
            y_row[i] = y_row[i] * inv * gamma_row[i];
        }
        return;
    }
    float sumsq = 0.0f;
    for (int i = 0; i < dv; ++i) {
        sumsq += o_row[i] * o_row[i];
    }
    const float inv = inv_sqrt_pos(sumsq / static_cast<float>(dv) + eps);
    for (int i = 0; i < dv; ++i) {
        const float weighted = f32_mul_rn(f32_mul_rn(inv, o_row[i]), gamma_row[i]);
        y_row[i] = weighted * apply_out_gate_act(z_row[i], gate_act);
    }
}

STRATA_GDN_HD void out_norm_gated_row_f64(
    const float* o_row, const float* z_row, const float* gamma_row, float* y_row,
    int dv, float eps, OutGateAct gate_act, OutNormOpOrder order
) {
    if (order == OutNormOpOrder::GateThenNormGamma) {
        double sumsq = 0.0;
        for (int i = 0; i < dv; ++i) {
            const float g = o_row[i] * apply_out_gate_act(z_row[i], gate_act);
            y_row[i] = g;
            sumsq += static_cast<double>(g) * static_cast<double>(g);
        }
        const float inv = static_cast<float>(1.0 / sqrt(sumsq / static_cast<double>(dv) + static_cast<double>(eps)));
        for (int i = 0; i < dv; ++i) {
            y_row[i] = y_row[i] * inv * gamma_row[i];
        }
        return;
    }
    double sumsq = 0.0;
    for (int i = 0; i < dv; ++i) {
        const double v = static_cast<double>(o_row[i]);
        sumsq += v * v;
    }
    const float inv = static_cast<float>(1.0 / sqrt(sumsq / static_cast<double>(dv) + static_cast<double>(eps)));
    for (int i = 0; i < dv; ++i) {
        y_row[i] = o_row[i] * inv * gamma_row[i] * apply_out_gate_act(z_row[i], gate_act);
    }
}

STRATA_GDN_HD void out_norm_gated_row(
    const float* o_row, const float* z_row, const float* gamma_row, float* y_row,
    const GdnGdpConfig& cfg
) {
    if (cfg.out_norm_accum_f64) {
        out_norm_gated_row_f64(o_row, z_row, gamma_row, y_row, cfg.dv, cfg.out_norm_eps, cfg.out_gate_act, cfg.out_norm_order);
    } else {
        out_norm_gated_row_f32(o_row, z_row, gamma_row, y_row, cfg.dv, cfg.out_norm_eps, cfg.out_gate_act, cfg.out_norm_order);
    }
}

// ---------------------------------------------------------------------------
// Portable multi-token sequence step (host parity & Tier-0 reference)
//
// Shapes:
//   q:     [T, h_k, dk]
//   k:     [T, h_k, P, dk] (HhInner) or [T, P, h_k, dk] (HhOuter)
//   v:     [T, h_v, P, dv] (HhInner) or [T, P, h_v, dv] (HhOuter)
//   alpha: [T, h_v] (raw gate pre-activation; dt_bias may be nullptr)
//   beta:  [T, h_v, P] (HhInner) or [T, P, h_v] (HhOuter) (raw logits)
//   z:     [T, h_v, dv] (optional; if nullptr, raw recurrence output o is written)
//   gamma: [h_v, dv] (if gamma_shared_across_heads, [dv])
//   out:   [T, h_v, dv]
// ---------------------------------------------------------------------------

STRATA_GDN_HD void gdn_gdp_sequence_step_f32(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* alpha,
    const float* dt_bias,
    const float* a_param,
    const float* beta_raw,
    const float* z,
    const float* gamma,
    bool gamma_shared_across_heads,
    float* out,
    int T,
    const GdnGdpConfig& cfg
) {
    const int dk = cfg.dk;
    const int dv = cfg.dv;
    const int hk = cfg.h_k;
    const int hv = cfg.h_v;
    const int P = cfg.householder_p;
    const int64_t k_step_stride = (cfg.hh_layout == HhLayout::HhOuter)
        ? (static_cast<int64_t>(hk) * dk)
        : static_cast<int64_t>(dk);
    const int64_t v_step_stride = (cfg.hh_layout == HhLayout::HhOuter)
        ? (static_cast<int64_t>(hv) * dv)
        : static_cast<int64_t>(dv);
    const int64_t b_step_stride = (cfg.hh_layout == HhLayout::HhOuter)
        ? static_cast<int64_t>(hv)
        : static_cast<int64_t>(1);

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < hv; ++h) {
            const int qh = qk_head_index(h, hk);
            const float* q_row = q + (static_cast<int64_t>(t) * hk + qh) * dk;
            const int64_t kh0 = hh_step_index(t, qh, 0, hk, P, cfg.hh_layout);
            const int64_t vh0 = hh_step_index(t, h, 0, hv, P, cfg.hh_layout);
            const float* k0 = k + kh0 * dk;
            const float* v0 = v + vh0 * dv;
            const float dt_h = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;
            const float dec = compute_decay_factor(alpha[static_cast<int64_t>(t) * hv + h], dt_h, a_param[h], cfg);
            float* o_row = out + (static_cast<int64_t>(t) * hv + h) * dv;

            if (cfg.state_layout == StateLayout::S_Hv_S && P == 1) {
                const float b_val = compute_beta(beta_raw[vh0], cfg.beta_safe_clamp);
                for (int j = 0; j < dv; ++j) {
                    o_row[j] = gdn_column_step(
                        state, q_row, k0, v0[j], dec, b_val, h, j, hv, dk, cfg.decay_order, cfg.out_scale_mode
                    );
                }
            } else {
                float beta_steps[kMaxHouseholder];
                for (int p = 0; p < P; ++p) {
                    const int64_t bp_idx = hh_step_index(t, h, p, hv, P, cfg.hh_layout);
                    beta_steps[p] = compute_beta(beta_raw[bp_idx], cfg.beta_safe_clamp);
                }
                for (int r = 0; r < dv; ++r) {
                    float* s_row = state + state_offset_gdp(h, r, 0, dv, dk);
                    o_row[r] = gdp_row_step(
                        s_row, q_row, k0, v0, beta_steps, dec,
                        dk, dv, r, P, k_step_stride, v_step_stride, 1, cfg.out_scale_mode
                    );
                }
                (void)b_step_stride;
            }

            if (z != nullptr && gamma != nullptr) {
                const float* z_row = z + (static_cast<int64_t>(t) * hv + h) * dv;
                const float* g_row = gamma_shared_across_heads ? gamma : (gamma + static_cast<int64_t>(h) * dv);
                out_norm_gated_row(o_row, z_row, g_row, o_row, cfg);
            }
        }
    }
}

} // namespace strata::primitives::gdn_gdp
