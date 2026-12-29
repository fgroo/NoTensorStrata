// primitives/residual/wide_hc/wide_hc.hpp - Canonical header-only Wide Hyper-Connection (WideResidual) primitive.
//
// Shared header-only helpers in namespace strata::residual::wide_hc:
//   - Zero STL / heap dependencies (no <cstring>, <vector>, <string>, malloc/new; uses __builtin_memcpy)
//   - Zero -fgpu-rdc requirement (all helpers __host__ __device__ __forceinline__ under CUDA/HIP)
//   - Captures every real repo diff in a small POD WideHcConfig (zero model-name branches):
//       1. ParamMode::Logit (Safetensors / ncx) vs ParamMode::Prebaked (GGUF / pack pre-resolved coeffs)
//       2. RetentionFormula::Direct (1 - mf + mf * sigmoid(r)) vs RetentionFormula::Complement (1 - mf * sigmoid(-r))
//       3. round_mix_bf16: true (nc_kernels / ncx BF16 round before sumsq) vs false (pack FP32)
//       4. use_fma: true (nc_kernels / ncx fmaf) vs false (pack explicit mul_rn + add_rn)
//       5. respect_active_mask: optional per-row active mask (pack)
//       6. num_streams (1..kMaxStreams, shipping default 3) & optional extra_update (routed + shared)
//       7. In-place vs out-of-place stream write, plus diagonal extraction for GGUF hc_*_mix.weight
#pragma once

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__forceinline__)
#define STRATA_WIDE_HC_HD __host__ __device__ __forceinline__
#define STRATA_WIDE_HC_D  __device__ __forceinline__
#else
#define STRATA_WIDE_HC_HD __host__ __device__ __attribute__((always_inline)) inline
#define STRATA_WIDE_HC_D  __device__ __attribute__((always_inline)) inline
#endif
#else
#define STRATA_WIDE_HC_HD inline
#define STRATA_WIDE_HC_D  inline
#endif

namespace strata::residual::wide_hc {

static constexpr int kMaxStreams = 8;

enum class ParamMode : uint8_t {
    Logit = 0,    // Raw logits: alpha=sig(r), w=2*sig(w), gamma=ret(r, max_forget)
    Prebaked = 1, // Pre-resolved scalar coefficients used verbatim
};

enum class RetentionFormula : uint8_t {
    Direct = 0,     // 1 - max_forget + max_forget * sigmoid(ret_logit)
    Complement = 1, // 1 - max_forget * sigmoid(-ret_logit)
};

struct WideHcConfig {
    int num_streams = 3;
    float max_forget = 0.1f;
    float eps = 1e-5f;
    ParamMode param_mode = ParamMode::Logit;
    RetentionFormula retention_formula = RetentionFormula::Direct;
    bool round_mix_bf16 = true;
    bool use_fma = true;
    bool respect_active_mask = false;
};

struct WideHcCoeffs {
    float read_alpha[kMaxStreams];
    float write_w[kMaxStreams];
    float retain_gamma[kMaxStreams];
};

// ---------------------------------------------------------------------------
// Config helpers & scalar primitives
// ---------------------------------------------------------------------------

STRATA_WIDE_HC_HD bool config_valid(const WideHcConfig& cfg) {
    return cfg.num_streams >= 1 && cfg.num_streams <= kMaxStreams &&
           cfg.eps >= 0.0f &&
           cfg.max_forget >= 0.0f && cfg.max_forget <= 1.0f;
}

STRATA_WIDE_HC_HD float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

STRATA_WIDE_HC_HD float add_rn(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

STRATA_WIDE_HC_HD float fma_or_muladd(float a, float b, float c, bool use_fma) {
    if (use_fma) {
        return fmaf(a, b, c);
    }
    return add_rn(mul_rn(a, b), c);
}

STRATA_WIDE_HC_HD float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

STRATA_WIDE_HC_HD float inv_sqrt_pos(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

STRATA_WIDE_HC_HD float compute_inv_rms(float sumsq, int hidden_dim, float eps) {
    return inv_sqrt_pos(sumsq / static_cast<float>(hidden_dim) + eps);
}

// ---------------------------------------------------------------------------
// Bit-exact BF16 conversion (matches nemochonk_kernels.cu, was nc_kernels.cu, sm_75..sm_120 & RDNA2)
// ---------------------------------------------------------------------------

STRATA_WIDE_HC_HD float bf16_bits_to_f32(uint16_t raw) {
    const uint32_t u = static_cast<uint32_t>(raw) << 16;
    float out = 0.0f;
    __builtin_memcpy(&out, &u, sizeof(float));
    return out;
}

STRATA_WIDE_HC_HD uint16_t f32_to_bf16_bits_rn(float x) {
    uint32_t i = 0u;
    __builtin_memcpy(&i, &x, sizeof(uint32_t));
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((i >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((i >> 16) & 1u);
    return static_cast<uint16_t>((i + bias) >> 16);
}

STRATA_WIDE_HC_HD float bf16_round(float x) {
    return bf16_bits_to_f32(f32_to_bf16_bits_rn(x));
}

STRATA_WIDE_HC_HD void bf16x2_to_f32x2(uint32_t pair_bits, float& out0, float& out1) {
    out0 = bf16_bits_to_f32(static_cast<uint16_t>(pair_bits & 0xFFFFu));
    out1 = bf16_bits_to_f32(static_cast<uint16_t>(pair_bits >> 16));
}

STRATA_WIDE_HC_HD uint32_t f32x2_to_bf16x2_bits(float a, float b) {
    const uint32_t lo = static_cast<uint32_t>(f32_to_bf16_bits_rn(a));
    const uint32_t hi = static_cast<uint32_t>(f32_to_bf16_bits_rn(b));
    return lo | (hi << 16);
}

// ---------------------------------------------------------------------------
// Coefficient resolution (Logit vs Prebaked, Direct vs Complement retention)
// ---------------------------------------------------------------------------

STRATA_WIDE_HC_HD float resolve_read_factor(float param, const WideHcConfig& cfg) {
    return (cfg.param_mode == ParamMode::Prebaked) ? param : sigmoid(param);
}

STRATA_WIDE_HC_HD float resolve_write_factor(float param, const WideHcConfig& cfg) {
    return (cfg.param_mode == ParamMode::Prebaked) ? param : (2.0f * sigmoid(param));
}

STRATA_WIDE_HC_HD float resolve_retain_factor(float param, const WideHcConfig& cfg) {
    if (cfg.param_mode == ParamMode::Prebaked) {
        return param;
    }
    if (cfg.retention_formula == RetentionFormula::Complement) {
        return 1.0f - cfg.max_forget * sigmoid(-param);
    }
    return 1.0f - cfg.max_forget + cfg.max_forget * sigmoid(param);
}

STRATA_WIDE_HC_HD WideHcCoeffs resolve_coeffs(
    const float* read_param,
    const float* write_param,
    const float* ret_param,
    const WideHcConfig& cfg
) {
    WideHcCoeffs c{};
    const int R = (cfg.num_streams <= kMaxStreams) ? cfg.num_streams : kMaxStreams;
    for (int r = 0; r < kMaxStreams; ++r) {
        c.read_alpha[r] = 0.0f;
        c.write_w[r] = 0.0f;
        c.retain_gamma[r] = 1.0f;
    }
    for (int r = 0; r < R; ++r) {
        if (read_param != nullptr) {
            c.read_alpha[r] = resolve_read_factor(read_param[r], cfg);
        }
        if (write_param != nullptr) {
            c.write_w[r] = resolve_write_factor(write_param[r], cfg);
        }
        if (ret_param != nullptr) {
            c.retain_gamma[r] = resolve_retain_factor(ret_param[r], cfg);
        }
    }
    return c;
}

// Extracts diagonal of row-major [R, R] hc_*_mix.weight (matches gguf_upload_hc_mix_diag).
STRATA_WIDE_HC_HD void extract_mix_diag(const float* mix_mat, int num_streams, float* diag_out) {
    for (int r = 0; r < num_streams; ++r) {
        diag_out[r] = mix_mat[r * num_streams + r];
    }
}

// ---------------------------------------------------------------------------
// Elementwise stream mix & update (register-safe for RDNA2 zero-spill kernels)
// ---------------------------------------------------------------------------

STRATA_WIDE_HC_HD float mix_value_r3(
    float s0, float s1, float s2,
    float f0, float f1, float f2,
    bool round_mix_bf16,
    bool use_fma
) {
    float m = 0.0f;
    if (use_fma) {
        m = fmaf(s0, f0, fmaf(s1, f1, s2 * f2));
    } else {
        m = add_rn(add_rn(mul_rn(f0, s0), mul_rn(f1, s1)), mul_rn(f2, s2));
    }
    return round_mix_bf16 ? bf16_round(m) : m;
}

STRATA_WIDE_HC_HD float update_stream_elem(
    float s, float u, float retain_gamma, float write_w, bool use_fma
) {
    if (use_fma) {
        return fmaf(s, retain_gamma, write_w * u);
    }
    return add_rn(mul_rn(retain_gamma, s), mul_rn(write_w, u));
}

// ---------------------------------------------------------------------------
// Fused 3-stream float4 register step (zero-branch device building block)
// Matches nc_wide_write_v4 + nc_wide_read_rmsnorm_v4 / ncx k_wide_step_v4
// ---------------------------------------------------------------------------

template <bool DoWrite, bool RoundBf16, bool UseFma>
STRATA_WIDE_HC_HD void wide_step_r3_x1(
    float& s0, float& s1, float& s2,
    float u,
    float w0, float w1, float w2,
    float r0, float r1, float r2,
    float f0, float f1, float f2,
    float& mix_out,
    float& sumsq_acc
) {
    if constexpr (DoWrite) {
        s0 = update_stream_elem(s0, u, r0, w0, UseFma);
        s1 = update_stream_elem(s1, u, r1, w1, UseFma);
        s2 = update_stream_elem(s2, u, r2, w2, UseFma);
    }
    const float m = mix_value_r3(s0, s1, s2, f0, f1, f2, RoundBf16, UseFma);
    mix_out = m;
    sumsq_acc = fma_or_muladd(m, m, sumsq_acc, UseFma);
}

// ---------------------------------------------------------------------------
// Portable row-level helpers (T = 1 row; streams layout [R][H] row-major)
// ---------------------------------------------------------------------------

STRATA_WIDE_HC_HD void embed_to_wide_streams_f32_row(
    const float* emb_row, float* streams_row, int hidden_dim, int num_streams
) {
    for (int r = 0; r < num_streams; ++r) {
        float* dst = streams_row + static_cast<int64_t>(r) * hidden_dim;
        for (int h = 0; h < hidden_dim; ++h) {
            dst[h] = emb_row[h];
        }
    }
}

STRATA_WIDE_HC_HD void embed_to_wide_streams_bf16_row(
    const uint16_t* emb_row, float* streams_row, int hidden_dim, int num_streams
) {
    for (int r = 0; r < num_streams; ++r) {
        float* dst = streams_row + static_cast<int64_t>(r) * hidden_dim;
        for (int h = 0; h < hidden_dim; ++h) {
            dst[h] = bf16_bits_to_f32(emb_row[h]);
        }
    }
}

STRATA_WIDE_HC_HD void wide_read_rmsnorm_f32_row(
    const float* streams_row,
    const float* read_alpha,
    const float* norm_w,
    float* out_row,
    int hidden_dim,
    const WideHcConfig& cfg,
    bool row_active = true
) {
    if (cfg.respect_active_mask && !row_active) {
        for (int h = 0; h < hidden_dim; ++h) out_row[h] = 0.0f;
        return;
    }
    const int R = cfg.num_streams;
    float sumsq = 0.0f;
    for (int h = 0; h < hidden_dim; ++h) {
        float m = 0.0f;
        if (R == 3) {
            m = mix_value_r3(
                streams_row[h],
                streams_row[static_cast<int64_t>(hidden_dim) + h],
                streams_row[static_cast<int64_t>(2) * hidden_dim + h],
                read_alpha[0], read_alpha[1], read_alpha[2],
                cfg.round_mix_bf16, cfg.use_fma);
        } else {
            for (int r = 0; r < R; ++r) {
                const float s = streams_row[static_cast<int64_t>(r) * hidden_dim + h];
                m = fma_or_muladd(s, read_alpha[r], m, cfg.use_fma);
            }
            if (cfg.round_mix_bf16) m = bf16_round(m);
        }
        sumsq = fma_or_muladd(m, m, sumsq, cfg.use_fma);
    }
    const float inv_rms = compute_inv_rms(sumsq, hidden_dim, cfg.eps);
    for (int h = 0; h < hidden_dim; ++h) {
        float m = 0.0f;
        if (R == 3) {
            m = mix_value_r3(
                streams_row[h],
                streams_row[static_cast<int64_t>(hidden_dim) + h],
                streams_row[static_cast<int64_t>(2) * hidden_dim + h],
                read_alpha[0], read_alpha[1], read_alpha[2],
                cfg.round_mix_bf16, cfg.use_fma);
        } else {
            for (int r = 0; r < R; ++r) {
                const float s = streams_row[static_cast<int64_t>(r) * hidden_dim + h];
                m = fma_or_muladd(s, read_alpha[r], m, cfg.use_fma);
            }
            if (cfg.round_mix_bf16) m = bf16_round(m);
        }
        const float scaled = mul_rn(m, inv_rms);
        out_row[h] = (norm_w != nullptr) ? mul_rn(scaled, norm_w[h]) : scaled;
    }
}

STRATA_WIDE_HC_HD void wide_read_rmsnorm_bf16_row(
    const float* streams_row,
    const float* read_alpha,
    const uint16_t* norm_w_bits,
    uint16_t* out_row_bits,
    int hidden_dim,
    const WideHcConfig& cfg,
    bool row_active = true
) {
    if (cfg.respect_active_mask && !row_active) {
        for (int h = 0; h < hidden_dim; ++h) out_row_bits[h] = 0u;
        return;
    }
    const int R = cfg.num_streams;
    float sumsq = 0.0f;
    for (int h = 0; h < hidden_dim; ++h) {
        float m = 0.0f;
        if (R == 3) {
            m = mix_value_r3(
                streams_row[h],
                streams_row[static_cast<int64_t>(hidden_dim) + h],
                streams_row[static_cast<int64_t>(2) * hidden_dim + h],
                read_alpha[0], read_alpha[1], read_alpha[2],
                cfg.round_mix_bf16, cfg.use_fma);
        } else {
            for (int r = 0; r < R; ++r) {
                const float s = streams_row[static_cast<int64_t>(r) * hidden_dim + h];
                m = fma_or_muladd(s, read_alpha[r], m, cfg.use_fma);
            }
            if (cfg.round_mix_bf16) m = bf16_round(m);
        }
        sumsq = fma_or_muladd(m, m, sumsq, cfg.use_fma);
    }
    const float inv_rms = compute_inv_rms(sumsq, hidden_dim, cfg.eps);
    for (int h = 0; h < hidden_dim; ++h) {
        float m = 0.0f;
        if (R == 3) {
            m = mix_value_r3(
                streams_row[h],
                streams_row[static_cast<int64_t>(hidden_dim) + h],
                streams_row[static_cast<int64_t>(2) * hidden_dim + h],
                read_alpha[0], read_alpha[1], read_alpha[2],
                cfg.round_mix_bf16, cfg.use_fma);
        } else {
            for (int r = 0; r < R; ++r) {
                const float s = streams_row[static_cast<int64_t>(r) * hidden_dim + h];
                m = fma_or_muladd(s, read_alpha[r], m, cfg.use_fma);
            }
            if (cfg.round_mix_bf16) m = bf16_round(m);
        }
        const float y = (m * inv_rms) * bf16_bits_to_f32(norm_w_bits[h]);
        out_row_bits[h] = f32_to_bf16_bits_rn(y);
    }
}

STRATA_WIDE_HC_HD void wide_write_f32_row(
    const float* streams_in_row,
    float* streams_out_row,
    const float* update_row,
    const float* extra_update_row,
    const float* write_w,
    const float* retain_gamma,
    int hidden_dim,
    const WideHcConfig& cfg,
    bool row_active = true
) {
    const int R = cfg.num_streams;
    if (cfg.respect_active_mask && !row_active) {
        const int64_t total = static_cast<int64_t>(R) * hidden_dim;
        for (int64_t i = 0; i < total; ++i) streams_out_row[i] = 0.0f;
        return;
    }
    for (int r = 0; r < R; ++r) {
        const float wr = write_w[r];
        const float gr = retain_gamma[r];
        const float* src = streams_in_row + static_cast<int64_t>(r) * hidden_dim;
        float* dst = streams_out_row + static_cast<int64_t>(r) * hidden_dim;
        for (int h = 0; h < hidden_dim; ++h) {
            float u = update_row[h];
            if (extra_update_row != nullptr) u = add_rn(u, extra_update_row[h]);
            dst[h] = update_stream_elem(src[h], u, gr, wr, cfg.use_fma);
        }
    }
}

STRATA_WIDE_HC_HD void wide_write_bf16_row(
    const float* streams_in_row,
    float* streams_out_row,
    const uint16_t* update_row_bits,
    const uint16_t* extra_update_row_bits,
    const float* write_w,
    const float* retain_gamma,
    int hidden_dim,
    const WideHcConfig& cfg,
    bool row_active = true
) {
    const int R = cfg.num_streams;
    if (cfg.respect_active_mask && !row_active) {
        const int64_t total = static_cast<int64_t>(R) * hidden_dim;
        for (int64_t i = 0; i < total; ++i) streams_out_row[i] = 0.0f;
        return;
    }
    for (int r = 0; r < R; ++r) {
        const float wr = write_w[r];
        const float gr = retain_gamma[r];
        const float* src = streams_in_row + static_cast<int64_t>(r) * hidden_dim;
        float* dst = streams_out_row + static_cast<int64_t>(r) * hidden_dim;
        for (int h = 0; h < hidden_dim; ++h) {
            float u = bf16_bits_to_f32(update_row_bits[h]);
            if (extra_update_row_bits != nullptr) {
                u = add_rn(u, bf16_bits_to_f32(extra_update_row_bits[h]));
            }
            dst[h] = update_stream_elem(src[h], u, gr, wr, cfg.use_fma);
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-token entrypoints (streams layout [T][R][H] row-major)
// ---------------------------------------------------------------------------

STRATA_WIDE_HC_HD void wide_read_rmsnorm_f32(
    const float* streams,
    const float* read_param,
    const float* norm_w,
    float* out,
    int T,
    int hidden_dim,
    const WideHcConfig& cfg,
    const uint8_t* active_mask = nullptr
) {
    const WideHcCoeffs c = resolve_coeffs(read_param, nullptr, nullptr, cfg);
    const int64_t stride = static_cast<int64_t>(cfg.num_streams) * hidden_dim;
    for (int t = 0; t < T; ++t) {
        const bool active = (active_mask == nullptr) || (active_mask[t] != 0u);
        wide_read_rmsnorm_f32_row(
            streams + static_cast<int64_t>(t) * stride,
            c.read_alpha,
            norm_w,
            out + static_cast<int64_t>(t) * hidden_dim,
            hidden_dim, cfg, active);
    }
}

STRATA_WIDE_HC_HD void wide_read_rmsnorm_bf16(
    const float* streams,
    const float* read_param,
    const uint16_t* norm_w_bits,
    uint16_t* out_bits,
    int T,
    int hidden_dim,
    const WideHcConfig& cfg,
    const uint8_t* active_mask = nullptr
) {
    const WideHcCoeffs c = resolve_coeffs(read_param, nullptr, nullptr, cfg);
    const int64_t stride = static_cast<int64_t>(cfg.num_streams) * hidden_dim;
    for (int t = 0; t < T; ++t) {
        const bool active = (active_mask == nullptr) || (active_mask[t] != 0u);
        wide_read_rmsnorm_bf16_row(
            streams + static_cast<int64_t>(t) * stride,
            c.read_alpha,
            norm_w_bits,
            out_bits + static_cast<int64_t>(t) * hidden_dim,
            hidden_dim, cfg, active);
    }
}

STRATA_WIDE_HC_HD void wide_write_f32(
    const float* streams_in,
    float* streams_out,
    const float* update,
    const float* extra_update,
    const float* write_param,
    const float* ret_param,
    int T,
    int hidden_dim,
    const WideHcConfig& cfg,
    const uint8_t* active_mask = nullptr
) {
    const WideHcCoeffs c = resolve_coeffs(nullptr, write_param, ret_param, cfg);
    const int64_t stride = static_cast<int64_t>(cfg.num_streams) * hidden_dim;
    for (int t = 0; t < T; ++t) {
        const bool active = (active_mask == nullptr) || (active_mask[t] != 0u);
        const float* ext = (extra_update != nullptr) ? (extra_update + static_cast<int64_t>(t) * hidden_dim) : nullptr;
        wide_write_f32_row(
            streams_in + static_cast<int64_t>(t) * stride,
            streams_out + static_cast<int64_t>(t) * stride,
            update + static_cast<int64_t>(t) * hidden_dim,
            ext,
            c.write_w, c.retain_gamma,
            hidden_dim, cfg, active);
    }
}

STRATA_WIDE_HC_HD void wide_write_bf16(
    const float* streams_in,
    float* streams_out,
    const uint16_t* update_bits,
    const uint16_t* extra_update_bits,
    const float* write_param,
    const float* ret_param,
    int T,
    int hidden_dim,
    const WideHcConfig& cfg,
    const uint8_t* active_mask = nullptr
) {
    const WideHcCoeffs c = resolve_coeffs(nullptr, write_param, ret_param, cfg);
    const int64_t stride = static_cast<int64_t>(cfg.num_streams) * hidden_dim;
    for (int t = 0; t < T; ++t) {
        const bool active = (active_mask == nullptr) || (active_mask[t] != 0u);
        const uint16_t* ext = (extra_update_bits != nullptr) ? (extra_update_bits + static_cast<int64_t>(t) * hidden_dim) : nullptr;
        wide_write_bf16_row(
            streams_in + static_cast<int64_t>(t) * stride,
            streams_out + static_cast<int64_t>(t) * stride,
            update_bits + static_cast<int64_t>(t) * hidden_dim,
            ext,
            c.write_w, c.retain_gamma,
            hidden_dim, cfg, active);
    }
}

} // namespace strata::residual::wide_hc
