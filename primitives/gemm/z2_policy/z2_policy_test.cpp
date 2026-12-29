// primitives/gemm/z2_policy/z2_policy_test.cpp - Host unit tests for the Z2 MXFP8 codec & dispatch policy.
//
// What is under test (PRODUCTION code, never a re-implementation inside the test):
//   quant/codecs/e4m3_ue8m0_rdna2.cuh (STRATA_E4M3_PLAIN_HOST build: plain g++, no HIP headers)
//     e4m3x4_to_half2x2_x2m8_bits / e4m3x2_lo|hi_to_half2_x2m8_bits : all 256 byte codes in each of the
//       4 lanes, then every 16-bit pair through both 2-byte entry points (2 x 65536 words, 262144
//       halves) -> value-exact against the FP64 oracle below. NaN codes 0x7F / 0xFF are asserted to
//       the documented +/-1.875h (they are NOT propagated as NaN).
//     e4m3_byte_to_f32_ref : all 256 codes (NaN codes -> +0.0f, documented).
//     ue8m0_to_f32_safe / apply_ue8m0_x256_safe : all 256 exponents x 10 scaled values incl. e = 0
//       (2^-127), e in 247..254 (finite, sign preserved, bit-exact) and e = 255 -> +0.0f.
//     f32_to_bf16_rne : round-to-nearest-even against an integer oracle (curated + ~1M swept values).
//   primitives/gemm/z2_policy/z2_dispatch.hpp
//     parse_precision_tier : valid / invalid / empty / null / heap-allocated "l" (ASan-visible) inputs.
//     probe_bf16_weight_range : FP16-exact thresholds pinned to the kernel's documented fast range.
//     choose_z2_bf16_route, precision_tier_name.
//
// Build & run (host only, one translation unit):
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -I<W>/quant/codecs -I<W>/primitives/gemm/z2_policy
//       z2_policy_test.cpp -o z2_policy_test && ./z2_policy_test
//   then again with -fsanitize=address,undefined -g.
// Exit code 0 = PASS, 1 = FAIL (every failing check is printed).
#include "e4m3_ue8m0_rdna2.cuh"
#include "z2_dispatch.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using strata::primitives::z2_policy::PrecisionTier;
using strata::primitives::z2_policy::WeightRangeStats;
using strata::primitives::z2_policy::Z2DispatchConfig;
using strata::primitives::z2_policy::Z2GemmRoute;
using strata::primitives::z2_policy::choose_z2_bf16_route;
using strata::primitives::z2_policy::parse_precision_tier;
using strata::primitives::z2_policy::precision_tier_name;
using strata::primitives::z2_policy::probe_bf16_weight_range;
using strata::quant::apply_ue8m0_x256_safe;
using strata::quant::e4m3_byte_to_f32_ref;
using strata::quant::e4m3x2_hi_to_half2_x2m8_bits;
using strata::quant::e4m3x2_lo_to_half2_x2m8_bits;
using strata::quant::e4m3x4_to_half2x2_x2m8_bits;
using strata::quant::f32_to_bf16_rne;
using strata::quant::ue8m0_to_f32_safe;

// ---------------------------------------------------------------------------------------------
// Independent FP64 oracle, written from the format definitions (IEEE binary16, OCP E4M3FN, UE8M0),
// not from the codec. Codec outputs are decoded to FP64 and compared with `==`.
// ---------------------------------------------------------------------------------------------

std::size_t g_checks = 0;
std::size_t g_failures = 0;

bool check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 40) std::fprintf(stderr, "FAIL %s\n", what);
    }
    return ok;
}

bool check_u32(const char* what, std::uint32_t id, std::uint32_t got, std::uint32_t expected) {
    ++g_checks;
    if (got != expected) {
        ++g_failures;
        if (g_failures <= 40) {
            std::fprintf(stderr, "FAIL %s [id=0x%x]: got 0x%08x expected 0x%08x\n", what,
                         static_cast<unsigned>(id), static_cast<unsigned>(got),
                         static_cast<unsigned>(expected));
        }
        return false;
    }
    return true;
}

std::uint32_t f32_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float f32_of_bits(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Same, with the exponent and the scaled value in the message (UE8M0 loops).
bool check_f32(const char* what, std::uint32_t e, float sub, float got, float expected) {
    ++g_checks;
    if (f32_bits(got) != f32_bits(expected)) {
        ++g_failures;
        if (g_failures <= 40) {
            std::fprintf(stderr, "FAIL %s [e=%u sub=0x%08x]: got 0x%08x expected 0x%08x\n", what,
                         static_cast<unsigned>(e), static_cast<unsigned>(f32_bits(sub)),
                         static_cast<unsigned>(f32_bits(got)), static_cast<unsigned>(f32_bits(expected)));
        }
        return false;
    }
    return true;
}

// IEEE binary16 -> FP64 (subnormals, Inf and NaN included).
double f16_to_f64(std::uint16_t h) {
    const std::uint32_t s = (h >> 15) & 1u;
    const std::uint32_t e = (h >> 10) & 0x1Fu;
    const std::uint32_t m = h & 0x3FFu;
    if (e == 31u) {
        if (m == 0u) return s ? -HUGE_VAL : HUGE_VAL;
        return std::nan("");
    }
    const double mag = (e == 0u)
        ? std::ldexp(static_cast<double>(m), -24)
        : std::ldexp(1.0 + static_cast<double>(m) / 1024.0, static_cast<int>(e) - 15);
    return s ? -mag : mag;
}

// OCP E4M3FN (s:1, e:4 bias 7, m:3). 0x7F / 0xFF are NaN (e = 15 & m = 7).
double e4m3_to_f64(std::uint32_t b, bool* is_nan) {
    const std::uint32_t s = (b >> 7) & 1u;
    const std::uint32_t e = (b >> 3) & 0xFu;
    const std::uint32_t m = b & 0x7u;
    *is_nan = (e == 15u && m == 7u);
    if (*is_nan) return std::nan("");
    const double mag = (e == 0u)
        ? std::ldexp(static_cast<double>(m), -9)                                   // 2^-6 * m/8
        : std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);  // 2^(e-7) * (1+m/8)
    return s ? -mag : mag;
}

// BF16 bits by truncation (test helper, independent of the production RNE encoder).
std::uint16_t bf16_trunc(float f) {
    return static_cast<std::uint16_t>(f32_bits(f) >> 16);
}

// BF16 bits assembled directly from the fields (sign, biased exponent, 7-bit mantissa).
std::uint16_t bf16_of(std::uint32_t sign, std::uint32_t exp, std::uint32_t mant) {
    return static_cast<std::uint16_t>((sign << 15) | (exp << 7) | mant);
}

// The codec returns FP16 * 2^-8 of the E4M3 value: half * 256 must equal the oracle exactly.
// NaN codes are the documented exception: 0x7F -> +1.875h (0x3F80), 0xFF -> -1.875h (0xBF80).
bool half_matches(std::uint16_t h, std::uint32_t b) {
    bool is_nan = false;
    const double ref = e4m3_to_f64(b, &is_nan);
    if (is_nan) return h == ((b & 0x80u) ? 0xBF80u : 0x3F80u);
    return f16_to_f64(h) * 256.0 == ref;
}

// ---------------------------------------------------------------------------------------------
// E4M3FN decode: all 256 codes, all lanes, every 16-bit pair
// ---------------------------------------------------------------------------------------------

void test_e4m3_all_codes() {
    // (a) Production 4-byte entry point: every code in every lane; the other lanes hold 0x00 (+0.0h).
    for (std::uint32_t lane = 0; lane < 4u; ++lane) {
        for (std::uint32_t b = 0; b < 256u; ++b) {
            const uint2 h = e4m3x4_to_half2x2_x2m8_bits(b << (8u * lane));
            const std::uint16_t halves[4] = {
                static_cast<std::uint16_t>(h.x & 0xFFFFu), static_cast<std::uint16_t>(h.x >> 16),
                static_cast<std::uint16_t>(h.y & 0xFFFFu), static_cast<std::uint16_t>(h.y >> 16)};
            for (std::uint32_t k = 0; k < 4u; ++k) {
                const std::uint32_t code = (k == lane) ? b : 0u;
                ++g_checks;
                if (!half_matches(halves[k], code)) {
                    ++g_failures;
                    if (g_failures <= 40) {
                        std::fprintf(stderr, "FAIL e4m3 code 0x%02x in lane %u: half %u = 0x%04x\n",
                                     static_cast<unsigned>(b), static_cast<unsigned>(lane),
                                     static_cast<unsigned>(k), static_cast<unsigned>(halves[k]));
                    }
                }
            }
        }
    }

    // (b) Both 2-byte entry points over every 16-bit pair (the same pair in bytes 0,1 and in bytes 2,3):
    // proves the gather keeps the two halves independent for every combination of codes.
    std::size_t bad_pairs = 0;
    for (std::uint32_t pair = 0; pair < 65536u; ++pair) {
        const std::uint32_t w = (pair << 16) | pair;
        const std::uint32_t lo = e4m3x2_lo_to_half2_x2m8_bits(w);
        const std::uint32_t hi = e4m3x2_hi_to_half2_x2m8_bits(w);
        g_checks += 4;
        const bool ok = half_matches(static_cast<std::uint16_t>(lo), pair & 0xFFu) &&
                        half_matches(static_cast<std::uint16_t>(lo >> 16), pair >> 8) &&
                        half_matches(static_cast<std::uint16_t>(hi), pair & 0xFFu) &&
                        half_matches(static_cast<std::uint16_t>(hi >> 16), pair >> 8);
        if (!ok) {
            ++bad_pairs;
            if (bad_pairs <= 10) {
                std::fprintf(stderr, "FAIL e4m3 pair 0x%04x: lo=0x%08x hi=0x%08x\n",
                             static_cast<unsigned>(pair), static_cast<unsigned>(lo),
                             static_cast<unsigned>(hi));
            }
        }
    }
    check(bad_pairs == 0, "e4m3: every 16-bit pair through e4m3x2_lo/hi is value-exact");

    // (c) NaN contract spelled out (what the header documents).
    const uint2 npos = e4m3x4_to_half2x2_x2m8_bits(0x0000007Fu);
    const uint2 nneg = e4m3x4_to_half2x2_x2m8_bits(0xFF000000u);
    check_u32("e4m3 NaN 0x7F decodes to +1.875h", 0x7Fu, npos.x & 0xFFFFu, 0x3F80u);
    check_u32("e4m3 NaN 0xFF decodes to -1.875h", 0xFFu, nneg.y >> 16, 0xBF80u);

    // (d) Largest finite code 0x7E (e=15, m=6 -> 448.0) is 1.75h = 0x3F00: the x2m8 scale keeps every
    // finite code inside the FP16 normal range (no Inf, no subnormal flush).
    const uint2 top = e4m3x4_to_half2x2_x2m8_bits(0x7E7Eu);
    check_u32("e4m3 0x7E -> 1.75h", 0x7Eu, top.x, 0x3F003F00u);
}

void test_e4m3_scalar_ref() {
    // e4m3_byte_to_f32_ref is the codec's own scalar reference: finite codes must equal the oracle bit
    // for bit; the NaN codes are documented to return +0.0f (both signs).
    for (std::uint32_t b = 0; b < 256u; ++b) {
        bool is_nan = false;
        const double ref = e4m3_to_f64(b, &is_nan);
        const float got = e4m3_byte_to_f32_ref(b);
        if (is_nan) {
            check_u32("e4m3_byte_to_f32_ref NaN -> +0.0f", b, f32_bits(got), 0u);
        } else {
            check_u32("e4m3_byte_to_f32_ref", b, f32_bits(got), f32_bits(static_cast<float>(ref)));
        }
    }
    // Input masking contract (b &= 0xFF): the high bits of the argument are ignored.
    check_u32("e4m3_byte_to_f32_ref masks to 8 bits", 0x1FFu, f32_bits(e4m3_byte_to_f32_ref(0x1FFu)),
              f32_bits(e4m3_byte_to_f32_ref(0xFFu)));
}

// ---------------------------------------------------------------------------------------------
// UE8M0: all 256 exponents, unscaled and folded by 256
// ---------------------------------------------------------------------------------------------

void test_ue8m0_all_exponents() {
    // ue8m0_to_f32_safe: e = 0 -> 2^-127 (FP32 subnormal 0x00400000), 1..254 -> 2^(e-127), 255 -> +0.0f.
    for (std::uint32_t e = 0; e < 256u; ++e) {
        const float expected = (e == 255u) ? 0.0f : static_cast<float>(std::ldexp(1.0, static_cast<int>(e) - 127));
        check_f32("ue8m0_to_f32_safe", e, 0.0f, ue8m0_to_f32_safe(e), expected);
    }
    check_u32("ue8m0_to_f32_safe e=0 is the 2^-127 subnormal", 0u, f32_bits(ue8m0_to_f32_safe(0u)), 0x00400000u);
    check_u32("ue8m0_to_f32_safe masks to 8 bits", 0x1FFu, f32_bits(ue8m0_to_f32_safe(0x1FFu)), 0u);

    // apply_ue8m0_x256_safe: the exact value is sub * 2^(e-127) * 2^8 = sub * 2^(e-119). The subs cover
    // both signs, +-0.0, a non-power-of-2 mantissa (0.1f) and the kernel's own sub = 1/256. e = 0 gives
    // FP32 subnormal results for the small subs; e in 247..254 is the extreme fold range; e = 255 is the
    // sentinel. Every finite case is compared bit for bit (no rounding, sign preserved incl. -0.0).
    const float subs[] = {1.0f / 256.0f, -1.0f / 256.0f, 3.0f / 128.0f, -3.0f / 128.0f,
                          1.0f, -1.0f, 0.1f, -0.1f, 0.0f, -0.0f};
    const double two_pow_128 = std::ldexp(1.0, 128);
    std::size_t extreme_cases = 0;
    for (std::uint32_t e = 0; e < 256u; ++e) {
        for (const float sub : subs) {
            const float out = apply_ue8m0_x256_safe(sub, e);
            if (e == 255u) {
                check_f32("apply_ue8m0_x256_safe e=255 -> +0.0f", e, sub, out, 0.0f);
                continue;
            }
            if (e >= 247u) ++extreme_cases;
            const double ref = static_cast<double>(sub) * std::ldexp(1.0, static_cast<int>(e) - 119);
            if (std::fabs(ref) >= two_pow_128) {
                // Beyond the FP32 range: the multiply overflows to +/-Inf with the sign intact.
                check_f32("apply_ue8m0_x256_safe overflow -> +/-Inf", e, sub, out,
                          (ref < 0.0) ? -HUGE_VALF : HUGE_VALF);
                continue;
            }
            check_f32("apply_ue8m0_x256_safe exact", e, sub, out, static_cast<float>(ref));
        }
    }
    check(extreme_cases == 8u * 10u, "apply_ue8m0_x256_safe: 8 extreme exponents x 10 subs exercised");
    // The extreme range stays finite for the kernel's sub = 1/256 (no sign-bit garbage, no Inf).
    for (std::uint32_t e = 247u; e < 255u; ++e) {
        const float out = apply_ue8m0_x256_safe(1.0f / 256.0f, e);
        check(std::isfinite(out) && out > 0.0f, "apply_ue8m0_x256_safe e in 247..254 finite for sub = 1/256");
    }
    // NaN / Inf subs propagate through the finite path; e = 255 still yields +0.0f.
    check(std::isnan(apply_ue8m0_x256_safe(std::nanf(""), 100u)), "apply_ue8m0_x256_safe propagates NaN sub");
    check(std::isinf(apply_ue8m0_x256_safe(HUGE_VALF, 0u)), "apply_ue8m0_x256_safe propagates Inf sub");
    check_f32("apply_ue8m0_x256_safe NaN sub, e=255 -> +0.0f", 255u, std::nanf(""),
              apply_ue8m0_x256_safe(std::nanf(""), 255u), 0.0f);
}

// ---------------------------------------------------------------------------------------------
// FP32 -> BF16 round-to-nearest-even (production output encoder of all three kernels)
// ---------------------------------------------------------------------------------------------

// Independent RNE oracle: round the 16 discarded bits of the magnitude explicitly, ties to even.
// (NaN is handled by the caller: the exact quiet payload is not part of the contract.)
std::uint16_t bf16_rne_oracle(float f) {
    const std::uint32_t u = f32_bits(f);
    const std::uint32_t mag = u & 0x7FFFFFFFu;
    std::uint32_t out = mag >> 16;
    const std::uint32_t rest = mag & 0xFFFFu;
    if (rest > 0x8000u || (rest == 0x8000u && (out & 1u) != 0u)) out += 1u;
    return static_cast<std::uint16_t>(((u >> 16) & 0x8000u) | out);
}

void test_f32_to_bf16_rne() {
    const float curated[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.14159265f, 65504.0f, 1e-40f, -1e-40f, 1.17549435e-38f,
        3.4028235e38f, 1.00390625f /* 1.0 | next bf16: tie, even -> 1.0 */, 1.01171875f /* tie, odd -> up */,
        -1.00390625f, -1.01171875f, 0.50048828125f /* tie at 0.5 -> even */, 0.500244140625f /* below tie */,
        HUGE_VALF, -HUGE_VALF};
    for (const float f : curated) {
        check_u32("f32_to_bf16_rne", f32_bits(f), f32_to_bf16_rne(f), bf16_rne_oracle(f));
    }
    // NaN: a NaN pattern with the sign kept.
    const std::uint16_t nan_pos = f32_to_bf16_rne(f32_of_bits(0x7F800001u));
    const std::uint16_t nan_neg = f32_to_bf16_rne(f32_of_bits(0xFFABCDEFu));
    check((nan_pos & 0x7FFFu) > 0x7F80u && (nan_pos & 0x8000u) == 0u, "f32_to_bf16_rne NaN keeps + sign");
    check((nan_neg & 0x7FFFu) > 0x7F80u && (nan_neg & 0x8000u) != 0u, "f32_to_bf16_rne NaN keeps - sign");
    // Sweep ~1M FP32 bit patterns (prime stride 4099 reaches every exponent and sign region).
    std::size_t bad = 0;
    for (std::uint64_t k = 0; k < (std::uint64_t{1} << 20); ++k) {
        const std::uint32_t u = static_cast<std::uint32_t>((k * 4099ull) & 0xFFFFFFFFull);
        const float f = f32_of_bits(u);
        if (std::isnan(f)) continue;
        if (f32_to_bf16_rne(f) != bf16_rne_oracle(f)) {
            ++bad;
            if (bad <= 10) {
                std::fprintf(stderr, "FAIL f32_to_bf16_rne 0x%08x: got 0x%04x expected 0x%04x\n",
                             static_cast<unsigned>(u), static_cast<unsigned>(f32_to_bf16_rne(f)),
                             static_cast<unsigned>(bf16_rne_oracle(f)));
            }
        }
    }
    g_checks += std::size_t{1} << 20;
    check(bad == 0, "f32_to_bf16_rne sweep (1M FP32 patterns)");
}

// ---------------------------------------------------------------------------------------------
// parse_precision_tier
// ---------------------------------------------------------------------------------------------

void test_parse_precision_tier() {
    struct Case { const char* s; bool ok; PrecisionTier tier; };
    const Case cases[] = {
        {"l0", true, PrecisionTier::L0_Lossless}, {"l1", true, PrecisionTier::L1_TunedHhs},
        {"l2", true, PrecisionTier::L2_Int8OptIn}, {"L0", true, PrecisionTier::L0_Lossless},
        {"L1", true, PrecisionTier::L1_TunedHhs}, {"L2", true, PrecisionTier::L2_Int8OptIn},
        {"0", true, PrecisionTier::L0_Lossless}, {"1", true, PrecisionTier::L1_TunedHhs},
        {"2", true, PrecisionTier::L2_Int8OptIn},
        {"l", false, PrecisionTier::L0_Lossless}, {"", false, PrecisionTier::L0_Lossless},
        {"l3", false, PrecisionTier::L0_Lossless}, {"x0", false, PrecisionTier::L0_Lossless},
        {"l0x", false, PrecisionTier::L0_Lossless}, {"L", false, PrecisionTier::L0_Lossless},
        {"ll", false, PrecisionTier::L0_Lossless}, {"l01", false, PrecisionTier::L0_Lossless},
        {"l00", false, PrecisionTier::L0_Lossless}, {"l22", false, PrecisionTier::L0_Lossless},
        {"l2x", false, PrecisionTier::L0_Lossless}, {"0x", false, PrecisionTier::L0_Lossless},
        {"12", false, PrecisionTier::L0_Lossless}, {"3", false, PrecisionTier::L0_Lossless},
        {"10", false, PrecisionTier::L0_Lossless}, {"l-1", false, PrecisionTier::L0_Lossless},
        {" l0", false, PrecisionTier::L0_Lossless}, {"l0 ", false, PrecisionTier::L0_Lossless},
        {"lx", false, PrecisionTier::L0_Lossless},
    };
    // A value no production path can produce: detects any write to `out` on a rejected input.
    const PrecisionTier untouched = static_cast<PrecisionTier>(99);
    for (const Case& c : cases) {
        PrecisionTier pt = untouched;
        const bool got = parse_precision_tier(c.s, pt);
        check(got == c.ok, "parse_precision_tier accept/reject");
        check(pt == (c.ok ? c.tier : untouched), "parse_precision_tier leaves out untouched on failure");
    }

    // Null pointer.
    PrecisionTier pt = untouched;
    check(!parse_precision_tier(nullptr, pt) && pt == untouched, "parse_precision_tier(nullptr)");

    // Heap-allocated one-character string: the pre-fix code evaluated s[2] for "l" and read one byte
    // past the terminator. AddressSanitizer only sees that on a heap copy (string literals are pooled
    // .rodata), so the "l" case is repeated here on an exact-size allocation.
    char* heap_l = new char[2];
    heap_l[0] = 'l';
    heap_l[1] = '\0';
    pt = untouched;
    check(!parse_precision_tier(heap_l, pt) && pt == untouched, "parse_precision_tier(heap \"l\")");
    delete[] heap_l;

    // The valid two-character form still parses from a heap copy (the fix must not reject it).
    char* heap_l0 = new char[3];
    heap_l0[0] = 'l';
    heap_l0[1] = '0';
    heap_l0[2] = '\0';
    pt = untouched;
    check(parse_precision_tier(heap_l0, pt) && pt == PrecisionTier::L0_Lossless, "parse_precision_tier(heap \"l0\")");
    delete[] heap_l0;

    // precision_tier_name(tier) parses back to the same tier.
    for (const PrecisionTier t : {PrecisionTier::L0_Lossless, PrecisionTier::L1_TunedHhs, PrecisionTier::L2_Int8OptIn}) {
        PrecisionTier back = untouched;
        check(parse_precision_tier(precision_tier_name(t), back) && back == t, "precision_tier_name round-trip");
    }
}

// ---------------------------------------------------------------------------------------------
// Weight-range probe: thresholds pinned to the kernel's documented fast range
// ---------------------------------------------------------------------------------------------

void test_probe_thresholds() {
    // Kernel contract: quant/kernels/arch/gfx1030/bf16_fdot2_guarded.cuh is_f32_fast_fdot2_safe() accepts
    // a value iff it is zero or its biased exponent is in [117, 141] ((exp - 117u) <= 24u, i.e. |v| in
    // [2^-10, 2^15)). That header is device-only (inline asm, __global__) and spells the bounds as
    // literals, and so does probe_bf16_weight_range, so this test pins the DISPATCH thresholds to the
    // kernel's documented fast range as its stated expectation: 117 and 141 inclusive.
    constexpr std::uint32_t kKernelFastMinExp = 117u;
    constexpr std::uint32_t kKernelFastMaxExp = 141u;

    for (const std::uint32_t sign : {0u, 1u}) {
        for (const std::uint32_t mant : {0u, 127u}) {
            const std::vector<std::uint16_t> wmin = {bf16_of(sign, kKernelFastMinExp, mant)};
            const WeightRangeStats smin = probe_bf16_weight_range(wmin.data(), wmin.size());
            check(smin.fp16_exact_safe && !smin.has_inf_or_nan && smin.min_nonzero_exp == 117u &&
                  smin.max_nonzero_exp == 117u, "probe: exponent 117 (2^-10) is FP16-exact");

            const std::vector<std::uint16_t> wmax = {bf16_of(sign, kKernelFastMaxExp, mant)};
            const WeightRangeStats smax = probe_bf16_weight_range(wmax.data(), wmax.size());
            check(smax.fp16_exact_safe && !smax.has_inf_or_nan && smax.min_nonzero_exp == 141u &&
                  smax.max_nonzero_exp == 141u, "probe: exponent 141 is FP16-exact");

            const std::vector<std::uint16_t> wbelow = {bf16_of(sign, kKernelFastMinExp - 1u, mant)};
            const WeightRangeStats sbelow = probe_bf16_weight_range(wbelow.data(), wbelow.size());
            check(!sbelow.fp16_exact_safe && !sbelow.has_inf_or_nan && sbelow.min_nonzero_exp == 116u &&
                  sbelow.max_nonzero_exp == 116u, "probe: exponent 116 is outside");

            const std::vector<std::uint16_t> wabove = {bf16_of(sign, kKernelFastMaxExp + 1u, mant)};
            const WeightRangeStats sabove = probe_bf16_weight_range(wabove.data(), wabove.size());
            check(!sabove.fp16_exact_safe && !sabove.has_inf_or_nan && sabove.min_nonzero_exp == 142u &&
                  sabove.max_nonzero_exp == 142u, "probe: exponent 142 is outside");
        }
    }

    // Full window [117, 141] with both ends present and zeros in between (zeros are skipped).
    const std::vector<std::uint16_t> wfull = {bf16_of(0, 117, 127), 0x0000u, 0x8000u, bf16_of(1, 141, 127)};
    const WeightRangeStats sfull = probe_bf16_weight_range(wfull.data(), wfull.size());
    check(sfull.fp16_exact_safe && !sfull.has_inf_or_nan && sfull.min_nonzero_exp == 117u &&
          sfull.max_nonzero_exp == 141u, "probe: [117, 141] window is exact");

    // A window that spills over either edge is not.
    const std::vector<std::uint16_t> wspill = {bf16_of(0, 117, 0), bf16_of(0, 142, 0)};
    const WeightRangeStats sspill = probe_bf16_weight_range(wspill.data(), wspill.size());
    check(!sspill.fp16_exact_safe && sspill.min_nonzero_exp == 117u && sspill.max_nonzero_exp == 142u,
          "probe: 117 + 142 is not exact");

    // BF16 subnormal (biased exponent 0) and exponent 254 are finite but outside the window.
    const std::vector<std::uint16_t> wsub = {0x0001u, 0x8000u};
    const WeightRangeStats ssub = probe_bf16_weight_range(wsub.data(), wsub.size());
    check(!ssub.fp16_exact_safe && !ssub.has_inf_or_nan && ssub.min_nonzero_exp == 0u &&
          ssub.max_nonzero_exp == 0u, "probe: BF16 subnormal is outside");
    const std::vector<std::uint16_t> w254 = {bf16_of(1, 254, 3)};
    const WeightRangeStats s254 = probe_bf16_weight_range(w254.data(), w254.size());
    check(!s254.fp16_exact_safe && !s254.has_inf_or_nan && s254.min_nonzero_exp == 254u &&
          s254.max_nonzero_exp == 254u, "probe: exponent 254 is finite but outside");

    // Exponent 255 (Inf/NaN) raises the flag and clears the exact flag.
    const std::vector<std::uint16_t> winf = {bf16_of(0, 200, 0), 0x7F80u};
    const WeightRangeStats sinf = probe_bf16_weight_range(winf.data(), winf.size());
    check(sinf.has_inf_or_nan && !sinf.fp16_exact_safe, "probe: Inf raises has_inf_or_nan");
    const std::vector<std::uint16_t> wnan = {0x7FC0u};
    check(probe_bf16_weight_range(wnan.data(), wnan.size()).has_inf_or_nan, "probe: NaN raises has_inf_or_nan");

    // All-zero, empty and null inputs are trivially exact.
    const std::vector<std::uint16_t> wzero = {0x0000u, 0x8000u, 0x0000u};
    const WeightRangeStats szero = probe_bf16_weight_range(wzero.data(), wzero.size());
    check(szero.fp16_exact_safe && !szero.has_inf_or_nan && szero.min_nonzero_exp == 255u &&
          szero.max_nonzero_exp == 0u, "probe: all-zero tensor is exact");
    const WeightRangeStats snull = probe_bf16_weight_range(nullptr, 16);
    check(snull.fp16_exact_safe && !snull.has_inf_or_nan, "probe: null pointer is exact");
    const WeightRangeStats sempty = probe_bf16_weight_range(wzero.data(), 0);
    check(sempty.fp16_exact_safe && !sempty.has_inf_or_nan, "probe: count 0 is exact");
}

// ---------------------------------------------------------------------------------------------
// Route selection across tiers and M / N thresholds
// ---------------------------------------------------------------------------------------------

void test_routing() {
    const std::vector<std::uint16_t> w_safe = {bf16_trunc(0.0f), bf16_trunc(-0.5f), bf16_trunc(128.0f)};
    const WeightRangeStats s_safe = probe_bf16_weight_range(w_safe.data(), w_safe.size());
    check(s_safe.fp16_exact_safe && !s_safe.has_inf_or_nan, "routing: safe weight set probes exact");
    const std::vector<std::uint16_t> w_huge = {bf16_trunc(1.0f), bf16_trunc(100000.0f)};
    const WeightRangeStats s_huge = probe_bf16_weight_range(w_huge.data(), w_huge.size());
    check(!s_huge.fp16_exact_safe && !s_huge.has_inf_or_nan, "routing: huge weight set probes unsafe");

    Z2DispatchConfig cfg;
    cfg.tier = PrecisionTier::L1_TunedHhs;
    cfg.has_verified_hhs_table = true;
    check(choose_z2_bf16_route(cfg, 8, 4096, s_safe, true) == Z2GemmRoute::SkinnyBf16Gemv, "route: M = 8 skinny");
    check(choose_z2_bf16_route(cfg, 16, 4096, s_safe, true) == Z2GemmRoute::SkinnyBf16Gemv, "route: M = 16 still skinny");
    check(choose_z2_bf16_route(cfg, 17, 4096, s_safe, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: M = 17 guarded");
    check(choose_z2_bf16_route(cfg, 128, 4096, s_safe, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: M = 128 guarded");
    check(choose_z2_bf16_route(cfg, 255, 4096, s_safe, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: M = 255 guarded");
    check(choose_z2_bf16_route(cfg, 512, 4096, s_safe, true) == Z2GemmRoute::TunedHhsGemm, "route: M = 512 N = 4096 tuned HHS");
    check(choose_z2_bf16_route(cfg, 512, 1024, s_safe, true) == Z2GemmRoute::TunedHhsGemm, "route: N = 1024 is the HHS minimum");
    check(choose_z2_bf16_route(cfg, 512, 1023, s_safe, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: N = 1023 below the HHS minimum");
    check(choose_z2_bf16_route(cfg, 512, 4096, s_huge, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: unsafe weights fall back");
    check(choose_z2_bf16_route(cfg, 512, 4096, s_safe, false) == Z2GemmRoute::GuardedFdot2Gemm, "route: unsafe activations fall back");

    cfg.tier = PrecisionTier::L0_Lossless;
    check(choose_z2_bf16_route(cfg, 512, 4096, s_safe, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: L0 never takes the tuned HHS route");
    cfg.tier = PrecisionTier::L2_Int8OptIn;
    check(choose_z2_bf16_route(cfg, 512, 4096, s_safe, true) == Z2GemmRoute::TunedHhsGemm, "route: L2 >= L1 keeps the HHS route");
    cfg.has_verified_hhs_table = false;
    check(choose_z2_bf16_route(cfg, 512, 4096, s_safe, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: no verified table -> guarded");
    cfg.has_verified_hhs_table = true;

    // The parsed tier drives routing end to end.
    PrecisionTier pt = static_cast<PrecisionTier>(99);
    check(parse_precision_tier("L0", pt) && pt == PrecisionTier::L0_Lossless, "route: L0 string parsed");
    cfg.tier = pt;
    check(choose_z2_bf16_route(cfg, 512, 4096, s_safe, true) == Z2GemmRoute::GuardedFdot2Gemm, "route: parsed L0 falls back to guarded");
}

}  // namespace

int main() {
    const std::size_t before_e4m3 = g_checks;
    test_e4m3_all_codes();
    test_e4m3_scalar_ref();
    const std::size_t n_e4m3 = g_checks - before_e4m3;

    const std::size_t before_ue8m0 = g_checks;
    test_ue8m0_all_exponents();
    const std::size_t n_ue8m0 = g_checks - before_ue8m0;

    const std::size_t before_bf16 = g_checks;
    test_f32_to_bf16_rne();
    const std::size_t n_bf16 = g_checks - before_bf16;

    const std::size_t before_parse = g_checks;
    test_parse_precision_tier();
    const std::size_t n_parse = g_checks - before_parse;

    test_probe_thresholds();
    test_routing();

    if (g_failures != 0) {
        std::fprintf(stderr, "z2_policy_test: FAIL (%zu of %zu checks failed)\n", g_failures, g_checks);
        return 1;
    }
    std::printf(
        "z2_policy_test: PASS (%zu checks: E4M3 256 codes x 4 lanes + 2x65536 pairs value-exact, NaN codes -> "
        "+/-1.875h [%zu]; UE8M0 256 exponents x 10 subs bit-exact incl. e=0, 247..254, 255->0 [%zu]; "
        "bf16 RNE 1M+sweep [%zu]; parse_precision_tier 28 strings + null + heap \"l\" [%zu]; "
        "probe thresholds 117..141; routing verified)\n",
        g_checks, n_e4m3, n_ue8m0, n_bf16, n_parse);
    return 0;
}
