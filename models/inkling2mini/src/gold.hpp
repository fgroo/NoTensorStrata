// src/inkling2mini/gold.hpp - the expert path's host reference in double, shared by chain_gold.cpp's chain and
// walk.cpp's --moe2-test: ggml's dequantization of the raw blocks, the dots over the Q8_1 activation as
// native_quantize_q8_1 makes it (what inkling2_moe.cu multiplies), SiTU, the activation as Q8_1 again.
#pragma once

#include "strata/inkling2/pack.hpp"

#include "ggml.h"

#include <cuda_fp16.h>

#define GGML_COMMON_DECL_C     // the block structs and IQ1S_DELTA (ggml's C forms): the host reads the raw blocks
#define GGML_COMMON_IMPL_C     // of the IQ1_S experts itself; ggml-base dequantizes everything
#include "../../../engine/third_party/ggml/ggml-common.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <vector>

namespace strata::inkling2::gold {

using Row = std::vector<double>;
constexpr int E = 2304, NFF = 1152;

inline double f16rd(double v) { const __half h = __float2half((float)v); return (double)__half2float(h); }

// native_quantize_q8_1's arithmetic: d = amax/127 in fp32, q = roundf(x/d), the stored scale fp16(d)
inline Row q81(const Row& x) {
    Row out(x.size());
    for (size_t blk = 0; blk < x.size() / 32; ++blk) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs((float)x[blk * 32 + j]));
        const float d = amax / 127.0f;
        const float d16 = (float)__half2float(__float2half(d));
        for (int j = 0; j < 32; ++j) {
            const float xi = (float)x[blk * 32 + j];
            const float q = amax == 0.f ? 0.f : std::round(xi / d);
            out[blk * 32 + j] = (double)d16 * (double)(int8_t)std::min(127.f, std::max(-127.f, q));
        }
    }
    return out;
}

// the expert path as the kernels compute it (inkling2_moe.cu): the input as Q8_1 - the walk's q81 mirror plus
// what the IQ1_S dot adds to it - the dots in double over ggml's dequantization of the raw blocks, SiTU, the
// activation as Q8_1 again, the down dot, s_gu / s_down from the blob tail
struct Q81Row {
    Row v;                      // [n] d16 * q
    Row s;                      // [n/32] fp16 of the warp sum of the block's ORIGINAL floats (native_quantize_q8_1's ds.y)
    Row d16;                    // [n/32] the stored fp16 block scale as float
    std::vector<int8_t> q;      // [n] the int8 codes
};
// `exact`: the row as it is (STRATA_INKLING_GOLD_EXACT: the chain's semantics in pure float64)
inline Q81Row q81s(const Row& x, bool exact) {
    Q81Row r{x, Row(x.size() / 32, 0.0), Row(x.size() / 32, 0.0), std::vector<int8_t>(x.size(), 0)};
    if (exact) { std::fill(r.d16.begin(), r.d16.end(), 1.0); return r; }
    r.v = q81(x);
    for (size_t blk = 0; blk < x.size() / 32; ++blk) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs((float)x[blk * 32 + j]));
        const float d = amax / 127.0f;
        r.d16[blk] = (float)__half2float(__float2half(d));
        for (int j = 0; j < 32; ++j) {
            const float xi = (float)x[blk * 32 + j];
            r.q[blk * 32 + j] = amax == 0.f ? (int8_t)0 : (int8_t)std::min(127.f, std::max(-127.f, std::round(xi / d)));
        }
    }
    for (size_t blk = 0; blk < x.size() / 32; ++blk) {
        float p[32];
        for (int j = 0; j < 32; ++j) p[j] = (float)x[blk * 32 + j];
        for (int o = 16; o > 0; o >>= 1) { float t[32]; for (int j = 0; j < 32; ++j) t[j] = p[j] + p[j ^ o]; std::memcpy(p, t, sizeof p); }
        r.s[blk] = f16rd(p[0]);
    }
    return r;
}

// ---- the gate/up dot calls as the kernels compute them (iq_vecdot.cuh, llama.cpp's contracts), in exact
// integer arithmetic with C's truncating divisions: one call = 32 values, `iqs` the call index inside the
// 256-value block (`blk`), the activation the q8_1 block `xb` of x. Validated against ggml's dequantization
// by the walk's --moe2-test (IQ1_S to 1e-6; the IQ2/IQ3 calls differ from a double product only by these
// truncations).
namespace detail {
inline uint16_t rd_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd_u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
// apply_signs_nib_pos lane by lane: bit i of the low nibble negates byte i
inline void signed_lanes(uint32_t g, uint32_t nib, int8_t out[4]) {
    for (int i = 0; i < 4; ++i) {
        const bool neg = (nib >> i) & 1u;
        const uint32_t gb = (g >> (8 * i)) & 0xFFu;
        out[i] = (int8_t)(uint8_t)(neg ? (~gb + 1u) : gb);
    }
}
inline int dp4(const int8_t* a, const int8_t* q) { return a[0] * q[0] + a[1] * q[1] + a[2] * q[2] + a[3] * q[3]; }
inline uint32_t signs7(uint32_t v) { return v ^ ((uint32_t)(std::popcount(v) & 1u) << 7); }
inline int block_bytes(int ty) { return ty == 16 ? 66 : ty == 17 ? 74 : ty == 18 ? 98 : ty == 19 ? 50 : ty == 22 ? 82 : 0; }
inline int call_step(int ty) { return ty == 19 ? 1 : 2; }   // Fmt<TY>::step
}  // namespace detail

/// F::dot of iq_vecdot.cuh for the gate/up types 16 (IQ2_XXS), 17 (IQ2_XS), 18 (IQ3_XXS), 19 (IQ1_S), 22 (IQ2_S).
inline double gu_call(int ty, const uint8_t* row, int blk, int iqs, const Q81Row& x, int xb) {
    using namespace detail;
    const int8_t* q = x.q.data() + xb * 32;
    const double dsx = x.d16[xb];
    const uint8_t* b = row + (size_t)blk * block_bytes(ty);
    const double dw = __half2float(__ushort_as_half(rd_u16(b)));
    auto dp = [&](const int8_t g[4], int j) { return dp4(g, q + 4 * j); };
    if (ty == 16) {   // IQ2_XXS: 4 index bytes + a 4-byte aux (7 sign bits per 8 values, a 4-bit scale) per call
        const uint8_t* qs = b + 2 + 4 * iqs;
        const uint32_t aux = rd_u32(qs + 4);
        int sumi = 0;
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint32_t qpair = rd_u16(qs + 2 * (k0 >> 2));
            const uint32_t idx = (k0 & 2) ? (qpair >> 8) : (qpair & 0xFFu);
            const uint64_t gp = iq2xxs_grid[idx];
            const uint32_t sg = signs7((aux >> (7 * k0 / 2)) & 0x7Fu);
            int8_t gl[4], gh[4];
            signed_lanes((uint32_t)gp, sg, gl);
            signed_lanes((uint32_t)(gp >> 32), sg >> 4, gh);
            sumi += dp(gl, k0) + dp(gh, k0 + 1);
        }
        return dw * dsx * (sumi * (int)((aux >> 27) | 1u) / 8);
    }
    if (ty == 17) {   // IQ2_XS: 4 words of a 9-bit index + 7 sign bits, a 4-bit scale per half
        const uint8_t* qs = b + 2 + 4 * iqs;
        const uint8_t sc = b[2 + 64 + iqs / 2];
        int s0 = 0, s1 = 0;
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qv = rd_u16(qs + l0);
            const uint64_t gp = iq2xs_grid[qv & 0x1FFu];
            const uint32_t sg = signs7(qv >> 9);
            int8_t gl[4], gh[4];
            signed_lanes((uint32_t)gp, sg, gl);
            signed_lanes((uint32_t)(gp >> 32), sg >> 4, gh);
            const int d = dp(gl, l0) + dp(gh, l0 + 1);
            if (l0 < 4) s0 += d; else s1 += d;
        }
        const int sumi = (s0 * (sc & 0xF) + s1 * (sc >> 4) + (s0 + s1) / 2) / 4;
        return dw * dsx * sumi;
    }
    if (ty == 18) {   // IQ3_XXS: 64 index bytes (8 per call: two 4-value grid lookups each) + 32 aux bytes
        // (a uint32 per call: 4 x 7 sign bits with parity, a 4-bit scale in its top bits)
        const uint8_t* qs = b + 2 + 4 * iqs;
        const uint32_t aux = rd_u32(b + 2 + 64 + 2 * iqs);
        int sumi = 0;
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qpair = rd_u16(qs + l0);
            const uint32_t sg = signs7((aux >> (7 * l0 / 2)) & 0x7Fu);
            int8_t gl[4], gh[4];
            signed_lanes(iq3xxs_grid[qpair & 0xFFu], sg, gl);
            signed_lanes(iq3xxs_grid[qpair >> 8], sg >> 4, gh);
            sumi += dp(gl, l0) + dp(gh, l0 + 1);
        }
        const int ls = (int)(aux >> 28);
        return dw * dsx * ((ls * sumi + sumi / 2) / 2);
    }
    if (ty == 19) {   // IQ1_S: 4 index bytes + qh (11 index bits, a 3-bit scale, the delta sign) per call
        const uint8_t* qs = b + 2 + 4 * iqs;
        const uint16_t qh = rd_u16(b + 34 + 2 * iqs);
        long long sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const int8_t* gr = (const int8_t*)(iq1s_grid + (qs[l] | (((qh >> (3 * l)) & 7) << 8)));
            for (int j = 0; j < 8; ++j) sumi += (long long)(gr[j] + 1) * q[l * 8 + j];
        }
        const double d1q = dw * (double)(((qh >> 11) & 0x0E) + 1);
        const double delta = -1.0 + double(IQ1S_DELTA) - double(qh & 0x8000) * (2.0 * double(IQ1S_DELTA) / 0x8000);
        return d1q * (dsx * (double)sumi + x.s[xb] * delta);
    }
    if (ty == 22) {   // IQ2_S: 4 index bytes (8 + 2 bits from qh) + 4 sign bytes + a 4-bit scale per half
        const uint8_t* qs = b + 2 + 2 * iqs;
        const int qh = b[2 + 64 + iqs / 2];
        const uint8_t* signs = b + 2 + 32 + 2 * iqs;
        const uint8_t sc = b[2 + 64 + 8 + iqs / 2];
        int s0 = 0, s1 = 0;
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint64_t gp = iq2s_grid[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
            const uint32_t sg = signs[l0 / 2];
            int8_t gl[4], gh[4];
            signed_lanes((uint32_t)gp, sg, gl);
            signed_lanes((uint32_t)(gp >> 32), sg >> 4, gh);
            const int d = dp(gl, l0) + dp(gh, l0 + 1);
            if (l0 < 4) s0 += d; else s1 += d;
        }
        const int sumi = (s0 * (sc & 0xF) + s1 * (sc >> 4) + (s0 + s1) / 2) / 4;
        return dw * dsx * sumi;
    }
    return 0.0;
}

// One expert's reference: ggml's dequantization of its blocks and the tail scales, then the two steps.
struct ExpertRef {
    std::vector<float> wgu, wdown;   // gate rows, up rows [2 NFF][E]; down [E][NFF]
    float s_gu = 0, s_down = 0;
    int gu_type = 0;
};

inline ExpertRef expert_weights(const Pack& p, int layer, int id) {
    const ExpertLayer& el = p.experts()[(size_t)layer];
    const uint8_t* blob = el.expert_blob(p.experts_data(), id);
    ExpertRef r;
    std::memcpy(&r.s_gu, blob + el.gu_bytes + el.down_bytes, 4);
    std::memcpy(&r.s_down, blob + el.gu_bytes + el.down_bytes + 8, 4);
    r.gu_type = el.gu_type;
    r.wdown.resize((size_t)E * NFF);
    ggml_get_type_traits((ggml_type)el.d_type)->to_float(blob + el.gu_bytes, r.wdown.data(), (int64_t)r.wdown.size());
    return r;
}

// the gate and up dots of one row as the kernels compute them (row_dot: the calls of the row summed, the
// activation Q8_1), SiTU applied: h [NFF]. `exact`: ggml's dequantized weights against the row in double.
inline Row expert_h(const Pack& p, int layer, int id, const ExpertRef& w, const Q81Row& xq, bool exact) {
    const int ty = w.gu_type;
    const uint8_t* blob = p.experts()[(size_t)layer].expert_blob(p.experts_data(), id);
    const int rb = detail::block_bytes(ty), step = detail::call_step(ty);
    const size_t row_bytes = (size_t)(E / 256) * rb;   // a gate row and an up row: 9 blocks each
    Row h(NFF);
    for (int i = 0; i < NFF; ++i) {
        double g = 0.0, u = 0.0;
        if (exact || rb == 0) {
            const float* wg = w.wgu.data() + (size_t)i * E;
            const float* wu = w.wgu.data() + (size_t)(NFF + i) * E;
            for (int k = 0; k < E; ++k) { const double xk = xq.v[k]; g += xk * (double)wg[k]; u += xk * (double)wu[k]; }
        } else {
            const uint8_t* gr = blob + (size_t)i * row_bytes;
            const uint8_t* ur = blob + (size_t)(NFF + i) * row_bytes;
            for (int blk = 0; blk < E / 256; ++blk)
                for (int c = 0; c < 8; ++c) {   // 8 calls per 256-value block: iqs = step * c, the q8_1 block blk * 8 + c
                    g += gu_call(ty, gr, blk, step * c, xq, blk * 8 + c);
                    u += gu_call(ty, ur, blk, step * c, xq, blk * 8 + c);
                }
        }
        g *= w.s_gu; u *= w.s_gu;
        h[i] = (4.0 * std::tanh(g / 4.0) / (1.0 + std::exp(-g))) * (25.0 * std::tanh(u / 25.0));
    }
    return h;
}

// the down dots of every output row against the activation as Q8_1: out [E], scaled by s_down (not weighted)
inline Row expert_down(const ExpertRef& w, const Q81Row& hq, bool exact) {
    Row out(E, 0.0);
    (void)exact;
    for (int n = 0; n < E; ++n) {
        double acc = 0.0;
        const float* wd = w.wdown.data() + (size_t)n * NFF;
        for (int k = 0; k < NFF; ++k) acc += hq.v[k] * (double)wd[k];
        out[n] = acc * w.s_down;
    }
    return out;
}

/// One expert end to end: the activation as the chain quantizes it (native_quantize_q8_1), the down dot over it.
inline void expert_gold(const Pack& p, int layer, int id, const Q81Row& xq, Row& out, bool exact) {
    ExpertRef w = expert_weights(p, layer, id);
    if (exact || detail::block_bytes(w.gu_type) == 0) {   // the pure-float64 chain: ggml's dequantized gate/up
        const uint8_t* blob = p.experts()[(size_t)layer].expert_blob(p.experts_data(), id);
        w.wgu.resize((size_t)2 * NFF * E);
        ggml_get_type_traits((ggml_type)w.gu_type)->to_float(blob, w.wgu.data(), (int64_t)w.wgu.size());
    }
    const Row h = expert_h(p, layer, id, w, xq, exact);
    out = expert_down(w, q81s(h, exact), exact);
}

}  // namespace strata::inkling2::gold
