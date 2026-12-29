// primitives/gemm/z2_policy/z2_dispatch.hpp - Pure POD Z2 lossless BF16/MXFP8 dispatch policy.
// Zero model-family names, zero HIP/CUDA deps, -std=c++20 -Wall -Wextra -Wpedantic -Werror clean.
// Governs lossless RDNA1+2 GEMM routing across decode (M<=16), medium prefill (17<=M<256),
// and large prefill (M>=256) with static weight exponent-range probing.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::primitives::z2_policy {

enum class PrecisionTier : int {
    L0_Lossless = 0,  // Weight-exact, FP32 accum + FP32/BF16 output, HHS=0, W8P=0, SDOT4_DENSE=0
    L1_TunedHhs = 1,  // L0 + SHA-256 verified V2 HHS (atomics=0) + Shell 5 skinny-M (KL <= 0.005)
    L2_Int8OptIn = 2  // Explicit opt-in INT8 prompt / aggressive quant (banner + telemetry required)
};

enum class Z2GemmRoute : int {
    SkinnyBf16Gemv = 0,     // M <= 16: lossless v_fma_f32 MUBUF GEMV (100% BW-bound, row-invariant)
    GuardedFdot2Gemm = 1,   // 17 <= M < 256 (or unsafe range / L0): 3-tier range-guarded v_dot2_f32_f16
    TunedHhsGemm = 2        // M >= 256 && N >= 1024 && range-safe && tier >= L1: tuned rocBLAS HHS_BH
};

struct WeightRangeStats {
    uint8_t min_nonzero_exp = 255;
    uint8_t max_nonzero_exp = 0;
    bool    has_inf_or_nan  = false;
    bool    fp16_exact_safe = false;  // true iff all finite non-zero BF16 weights lie in [2^-10, 2^14]
};

// Probe a static BF16 weight matrix ONCE at load time to determine whether its dynamic range is
// unconditionally FP16-exact (0 mantissa loss, 0 overflow, 0 subnormal flush).
inline WeightRangeStats probe_bf16_weight_range(const uint16_t* weights, size_t count) noexcept {
    WeightRangeStats st{};
    if (!weights || count == 0) {
        st.fp16_exact_safe = true;
        return st;
    }
    uint8_t min_e = 255;
    uint8_t max_e = 0;
    bool bad = false;

    for (size_t i = 0; i < count; ++i) {
        const uint16_t mag = static_cast<uint16_t>(weights[i] & 0x7FFFu);
        if (mag == 0u) continue;
        const uint8_t exp = static_cast<uint8_t>(mag >> 7);
        if (exp == 255u) {
            bad = true;
            break;
        }
        if (exp < min_e) min_e = exp;
        if (exp > max_e) max_e = exp;
    }

    st.min_nonzero_exp = min_e;
    st.max_nonzero_exp = max_e;
    st.has_inf_or_nan = bad;
    if (bad) {
        st.fp16_exact_safe = false;
    } else if (min_e > max_e) {
        // All-zero tensor is trivially exact in FP16.
        st.fp16_exact_safe = true;
    } else {
        // BF16 biased exponent in [117, 141] <=> |w| in [2^-10, 2^14] (strictly inside FP16 normal range).
        st.fp16_exact_safe = (min_e >= 117u && max_e <= 141u);
    }
    return st;
}

struct Z2DispatchConfig {
    PrecisionTier tier = PrecisionTier::L1_TunedHhs;
    int           skinny_max_m = 16;
    int           hhs_min_m = 256;
    int           hhs_min_n = 1024;
    bool          has_verified_hhs_table = false;
};

// Choose the optimal lossless route for a BF16 linear projection [M, K] x [N, K]^T.
inline Z2GemmRoute choose_z2_bf16_route(
    const Z2DispatchConfig& cfg,
    int M,
    int N,
    const WeightRangeStats& w_stats,
    bool acts_range_safe) noexcept
{
    if (M <= cfg.skinny_max_m) {
        return Z2GemmRoute::SkinnyBf16Gemv;
    }
    if (cfg.tier >= PrecisionTier::L1_TunedHhs
        && cfg.has_verified_hhs_table
        && M >= cfg.hhs_min_m
        && N >= cfg.hhs_min_n
        && w_stats.fp16_exact_safe
        && acts_range_safe) {
        return Z2GemmRoute::TunedHhsGemm;
    }
    return Z2GemmRoute::GuardedFdot2Gemm;
}

// Parse --precision-tier / STRATA_PRECISION_TIER string ("l0", "l1", "l2"; case-insensitive; the bare
// digits "0"/"1"/"2" are accepted too). Never reads past the terminating NUL; on failure returns false
// and leaves `out` unchanged.
inline bool parse_precision_tier(const char* s, PrecisionTier& out) noexcept {
    if (!s || !*s) return false;
    const char c0 = (s[0] >= 'A' && s[0] <= 'Z') ? static_cast<char>(s[0] - 'A' + 'a') : s[0];
    // s[2] exists only once s[1] is known non-NUL: the former `c0 == 'l' && s[2] == '\0'` test read one
    // byte past the terminator for the one-character input "l" (ASan heap-buffer-overflow).
    if (c0 == 'l' && s[1] != '\0' && s[2] == '\0') {
        if (s[1] == '0') { out = PrecisionTier::L0_Lossless; return true; }
        if (s[1] == '1') { out = PrecisionTier::L1_TunedHhs; return true; }
        if (s[1] == '2') { out = PrecisionTier::L2_Int8OptIn; return true; }
    }
    if (s[0] == '0' && s[1] == '\0') { out = PrecisionTier::L0_Lossless; return true; }
    if (s[0] == '1' && s[1] == '\0') { out = PrecisionTier::L1_TunedHhs; return true; }
    if (s[0] == '2' && s[1] == '\0') { out = PrecisionTier::L2_Int8OptIn; return true; }
    return false;
}

inline const char* precision_tier_name(PrecisionTier tier) noexcept {
    switch (tier) {
        case PrecisionTier::L0_Lossless:  return "L0";
        case PrecisionTier::L1_TunedHhs:  return "L1";
        case PrecisionTier::L2_Int8OptIn: return "L2";
    }
    return "L1";
}

}  // namespace strata::primitives::z2_policy
