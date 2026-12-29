#pragma once
// engine/src/glimmer15/fq4_cpu_avx2.hpp
// CPU AVX2 kernels for FQ4_256 (lossless split-half Meta fractional_q4, 132 B / 256 weights = 4.125 bpw).
// Tailored for Ryzen 7 5800X3D (AVX2, no AVX-512/VNNI) CPU-offloaded Muse-Glimmer 1.5 layers.
//
// Exact match with glimmer_int4_rdna2.cuh::BlockFq4_256 and tools/glimmer_lean_quant.py.

#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::glimmer::fq4_cpu {

struct __attribute__((packed)) BlockFq4_256 {
    uint16_t d;        // fp16 weight_scale
    uint16_t off;      // fp16 fractional weight_offset
    uint8_t  qs[128];  // 8 sub-blocks x 16 B split-half uint4 (lo -> 0..15, hi -> 16..31)
};
static_assert(sizeof(BlockFq4_256) == 132, "BlockFq4_256 must be 132 bytes");

struct BlockQ8_1 {
    uint16_t d;
    uint16_t s;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_fp16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = (mant & (round_bit - 1)) != 0 ? 1u : 0u;
        uint32_t m = mant >> shift;
        if (((mant & round_bit) != 0) && (sticky || (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) { m = 0; ++exp; if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u); }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

// Lossless bijection: Meta fractional_q4 (low_nibble_even_col) <-> split-half FQ4_256
inline void repack_meta_to_fq4(const uint8_t* packed_meta, const uint16_t* scale_meta,
                               const uint16_t* offset_meta, BlockFq4_256* dst, int64_t n_blocks) {
    for (int64_t b = 0; b < n_blocks; ++b) {
        dst[b].d = scale_meta[b];
        dst[b].off = offset_meta[b];
        const uint8_t* src = packed_meta + b * 128;
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* s = src + sb * 16;
            uint8_t* q = dst[b].qs + sb * 16;
            for (int j = 0; j < 8; ++j) {
                const uint8_t p0 = s[j];       // (w[2j], w[2j+1])
                const uint8_t p1 = s[j + 8];   // (w[2j+16], w[2j+17])
                q[2 * j]     = static_cast<uint8_t>((p0 & 0x0Fu) | ((p1 & 0x0Fu) << 4));
                q[2 * j + 1] = static_cast<uint8_t>((p0 >> 4)     | (p1 & 0xF0u));
            }
        }
    }
}

inline void unpack_fq4_to_meta(const BlockFq4_256* src, uint8_t* packed_meta,
                               uint16_t* scale_meta, uint16_t* offset_meta, int64_t n_blocks) {
    for (int64_t b = 0; b < n_blocks; ++b) {
        scale_meta[b] = src[b].d;
        offset_meta[b] = src[b].off;
        uint8_t* d = packed_meta + b * 128;
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* q = src[b].qs + sb * 16;
            uint8_t* s = d + sb * 16;
            for (int j = 0; j < 8; ++j) {
                const uint8_t a = q[2 * j];
                const uint8_t c = q[2 * j + 1];
                s[j]     = static_cast<uint8_t>((a & 0x0Fu) | ((c & 0x0Fu) << 4));
                s[j + 8] = static_cast<uint8_t>((a >> 4)    | (c & 0xF0u));
            }
        }
    }
}

inline void quantize_q8_1_row(const float* x, BlockQ8_1* y, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f, sum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j];
            const float av = std::fabs(v);
            if (av > amax) amax = av;
            sum += v;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = f32_to_fp16_rn(d > 65504.0f ? 65504.0f : d);
        y[b].s = f32_to_fp16_rn(std::fabs(sum) > 65504.0f ? std::copysign(65504.0f, sum) : sum);
        for (int j = 0; j < 32; ++j) {
            int q = (amax == 0.0f) ? 0 : static_cast<int>(std::lround(xb[j] * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[b].qs[j] = static_cast<int8_t>(q);
        }
    }
}

// Reference scalar dot product (for parity tests).
inline float fq4_dot_q8_1_scalar(const BlockFq4_256* w, const BlockQ8_1* x, int n_in) {
    const int n_kb = n_in >> 8;
    float acc = 0.0f;
    for (int kbx = 0; kbx < n_kb; ++kbx) {
        const float d = fp16_to_f32(w[kbx].d);
        const float off = fp16_to_f32(w[kbx].off);
        float sq = 0.0f, s1 = 0.0f;
        for (int sb = 0; sb < 8; ++sb) {
            const BlockQ8_1& xb = x[kbx * 8 + sb];
            const float dx = fp16_to_f32(xb.d);
            const uint8_t* qs = w[kbx].qs + sb * 16;
            int dq = 0, d1 = 0;
            for (int j = 0; j < 16; ++j) {
                const int wlo = qs[j] & 0x0F;
                const int whi = qs[j] >> 4;
                const int xlo = xb.qs[j];
                const int xhi = xb.qs[j + 16];
                dq += wlo * xlo + whi * xhi;
                d1 += xlo + xhi;
            }
            sq += dx * static_cast<float>(dq);
            s1 += dx * static_cast<float>(d1);
        }
        acc += d * (sq + off * s1);
    }
    return acc;
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

// Fast AVX2 single-row dot: unsigned uint4 (0..15) x signed int8 (-127..127) via _mm256_maddubs_epi16.
// Max pair product = 2 * 15 * 127 = 3810 << 32767 (never saturates).
inline float fq4_dot_q8_1_avx2(const BlockFq4_256* w, const BlockQ8_1* x, int n_in) {
    const int n_kb = n_in >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc_vec = _mm256_setzero_ps();

    for (int kbx = 0; kbx < n_kb; ++kbx) {
        if (kbx + 2 < n_kb) _mm_prefetch(reinterpret_cast<const char*>(&w[kbx + 2]), _MM_HINT_T0);
        const float d = fp16_to_f32(w[kbx].d);
        const float off = fp16_to_f32(w[kbx].off);
        const __m256 d_v = _mm256_set1_ps(d);
        const __m256 doff_v = _mm256_set1_ps(d * off);
        const BlockQ8_1* xb = x + kbx * 8;

        // Load 8 sub-blocks (16B each) as 4 pairs of 32B. Each 128-bit lane holds 16B = 1 sub-block (32 weights).
        __m256 sub_q = _mm256_setzero_ps();
        __m256 sub_1 = _mm256_setzero_ps();
        for (int sb = 0; sb < 8; ++sb) {
            const __m128i wp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[kbx].qs + sb * 16));
            const __m256i w256 = _mm256_set_m128i(_mm_srli_epi16(wp, 4), wp); // lo=0..15, hi=16..31
            const __m256i wu = _mm256_and_si256(w256, m4);
            const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[sb].qs));
            const __m256i pq = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xq), ones16);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xq), ones16);
            const __m256 dx = _mm256_set1_ps(fp16_to_f32(xb[sb].d));
            sub_q = _mm256_fmadd_ps(dx, _mm256_cvtepi32_ps(pq), sub_q);
            sub_1 = _mm256_fmadd_ps(dx, _mm256_cvtepi32_ps(p1), sub_1);
        }
        acc_vec = _mm256_fmadd_ps(d_v, sub_q, _mm256_fmadd_ps(doff_v, sub_1, acc_vec));
    }
    return hsum256_ps(acc_vec);
}

// 4-row batched AVX2 dot (reuses X_q8_1 and sdot(1, x) across 4 output rows — Ryzen 7 5800X3D DDR4 winner).
inline void fq4_dot_q8_1_x4_avx2(const BlockFq4_256* w0, const BlockFq4_256* w1,
                                 const BlockFq4_256* w2, const BlockFq4_256* w3,
                                 const BlockQ8_1* x, int n_in, float out[4]) {
    const int n_kb = n_in >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

    for (int kbx = 0; kbx < n_kb; ++kbx) {
        const BlockQ8_1* xb = x + kbx * 8;
        __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
        __m256 q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        for (int sb = 0; sb < 8; ++sb) {
            const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[sb].qs));
            const __m256 dx = _mm256_set1_ps(fp16_to_f32(xb[sb].d));
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xq), ones16);
            s1 = _mm256_fmadd_ps(dx, _mm256_cvtepi32_ps(p1), s1);

            auto acc_row = [&](const BlockFq4_256* wr, __m256& qacc) {
                const __m128i wp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr[kbx].qs + sb * 16));
                const __m256i wu = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(wp, 4), wp), m4);
                const __m256i pq = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xq), ones16);
                qacc = _mm256_fmadd_ps(dx, _mm256_cvtepi32_ps(pq), qacc);
            };
            acc_row(w0, q0);
            acc_row(w1, q1);
            acc_row(w2, q2);
            acc_row(w3, q3);
        }
        auto finish = [&](const BlockFq4_256* wr, __m256 qacc, __m256& acc) {
            const float d = fp16_to_f32(wr[kbx].d);
            const float off = fp16_to_f32(wr[kbx].off);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), qacc, _mm256_fmadd_ps(_mm256_set1_ps(d * off), s1, acc));
        };
        finish(w0, q0, a0);
        finish(w1, q1, a1);
        finish(w2, q2, a2);
        finish(w3, q3, a3);
    }
    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    out[2] = hsum256_ps(a2);
    out[3] = hsum256_ps(a3);
}
#endif

} // namespace strata::glimmer::fq4_cpu

