// ncx_cpu_expert_ggufq.cpp - AVX2+FMA+F16C int8-activation dots for the GGUF IQ expert codes (compiled with
// -mavx2 -mfma -mf16c, called only after a runtime CPU check; the scalar fp32 path stays the fallback).
//
// Template-specialized per GGUF IQ code, 4-row unrolled (4x activation reuse & L1 gather ILP), with
// bit-exact precomputed zero-block / zero-section skipping for ReLU^2-sparse W2 activations.
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#define NCX_GGUF_IQ_HOST_ONLY
#include "nemochonk_gguf_iq.hpp"

#include "nemochonk_cpu_expert_ggufq.hpp"

#include <immintrin.h>

namespace nemochonk::cpux {

namespace {

inline int hsum_epi32_8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extractf128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

inline int hsum_epi32_4(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

struct SignTables {
    alignas(64) uint64_t k7[128];
    alignas(64) uint64_t k8[256];
    SignTables() {
        for (int v = 0; v < 256; ++v) {
            uint64_t w = 0;
            for (int j = 0; j < 8; ++j) w |= (uint64_t)(((v >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
            k8[v] = w;
        }
        for (int v = 0; v < 128; ++v) k7[v] = k8[ksigns_iq2xs[v]];
    }
};

const SignTables& signs() {
    static const SignTables t;
    return t;
}

template <int CODE>
__attribute__((always_inline)) inline int sec_dot_t(const uint8_t* __restrict__ sb, int wsb,
                                                    const __m256i q8v, const __m256i ones16,
                                                    const SignTables& S) {
    if constexpr (CODE == gguf_iq::CODE_IQ3_XXS) {
        const uint32_t aux = gguf_iq::ld_u32_le(sb + 66 + 4 * wsb);
        const uint8_t* qs = sb + 2 + 8 * wsb;
        const __m256i q2 = _mm256_set_epi32((int)iq3xxs_grid[qs[7]], (int)iq3xxs_grid[qs[6]], (int)iq3xxs_grid[qs[5]],
                                            (int)iq3xxs_grid[qs[4]], (int)iq3xxs_grid[qs[3]], (int)iq3xxs_grid[qs[2]],
                                            (int)iq3xxs_grid[qs[1]], (int)iq3xxs_grid[qs[0]]);
        const __m256i sg = _mm256_set_epi64x((long long)S.k7[(aux >> 21) & 127], (long long)S.k7[(aux >> 14) & 127],
                                             (long long)S.k7[(aux >> 7) & 127], (long long)S.k7[aux & 127]);
        const __m256i d16 = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg));
        const int sumi = hsum_epi32_8(_mm256_madd_epi16(d16, ones16));
        const int ls = (int)(aux >> 28);
        return (ls * sumi + sumi / 2) / 2;
    } else if constexpr (CODE == gguf_iq::CODE_IQ3_S) {
        const uint8_t qhb = sb[66 + wsb];
        const uint8_t scb = sb[106 + (wsb >> 1)];
        const uint8_t* qs = sb + 2 + 8 * wsb;
        const uint8_t* sgs = sb + 74 + 4 * wsb;
        const __m256i q2 = _mm256_set_epi32(
            (int)iq3s_grid[qs[7] | ((qhb << 1) & 0x100)], (int)iq3s_grid[qs[6] | ((qhb << 2) & 0x100)],
            (int)iq3s_grid[qs[5] | ((qhb << 3) & 0x100)], (int)iq3s_grid[qs[4] | ((qhb << 4) & 0x100)],
            (int)iq3s_grid[qs[3] | ((qhb << 5) & 0x100)], (int)iq3s_grid[qs[2] | ((qhb << 6) & 0x100)],
            (int)iq3s_grid[qs[1] | ((qhb << 7) & 0x100)], (int)iq3s_grid[qs[0] | ((qhb << 8) & 0x100)]);
        const __m256i sg = _mm256_set_epi64x((long long)S.k8[sgs[3]], (long long)S.k8[sgs[2]], (long long)S.k8[sgs[1]],
                                             (long long)S.k8[sgs[0]]);
        const __m256i d16 = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg));
        const int sumi = hsum_epi32_8(_mm256_madd_epi16(d16, ones16));
        const int ls = 1 + 2 * ((wsb & 1) ? (scb >> 4) : (scb & 0xF));
        return sumi * ls;
    } else if constexpr (CODE == gguf_iq::CODE_IQ2_XXS) {
        const uint32_t aux0 = gguf_iq::ld_u32_le(sb + 2 + 8 * wsb);
        const uint32_t aux1 = gguf_iq::ld_u32_le(sb + 2 + 8 * wsb + 4);
        const __m256i q2 = _mm256_set_epi64x((long long)iq2xxs_grid[(aux0 >> 24) & 0xFF], (long long)iq2xxs_grid[(aux0 >> 16) & 0xFF],
                                             (long long)iq2xxs_grid[(aux0 >> 8) & 0xFF], (long long)iq2xxs_grid[aux0 & 0xFF]);
        const __m256i sg = _mm256_set_epi64x((long long)S.k7[(aux1 >> 21) & 127], (long long)S.k7[(aux1 >> 14) & 127],
                                             (long long)S.k7[(aux1 >> 7) & 127], (long long)S.k7[aux1 & 127]);
        const __m256i d16 = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg));
        const int sumi = hsum_epi32_8(_mm256_madd_epi16(d16, ones16));
        const int ls = (int)((aux1 >> 27) | 1u);
        return sumi * ls / 8;
    } else if constexpr (CODE == gguf_iq::CODE_IQ2_XS) {
        const __m256i q2 = _mm256_set_epi64x(
            (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 6) & 511u],
            (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 4) & 511u],
            (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 2) & 511u],
            (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 0) & 511u]);
        const __m256i sg = _mm256_set_epi64x(
            (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 6) >> 9], (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 4) >> 9],
            (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 2) >> 9], (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 0) >> 9]);
        const __m256i d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg)), ones16);
        const int sumi0 = hsum_epi32_4(_mm256_castsi256_si128(d32));
        const int sumi1 = hsum_epi32_4(_mm256_extractf128_si256(d32, 1));
        const int ls0 = sb[66 + wsb] & 0xF, ls1 = sb[66 + wsb] >> 4;
        return (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    } else {
        const uint8_t qhb = sb[66 + wsb];
        const __m256i q2 = _mm256_set_epi64x(
            (long long)iq2s_grid[sb[2 + 4 * wsb + 3] | ((qhb << (8 - 6)) & 0x300)],
            (long long)iq2s_grid[sb[2 + 4 * wsb + 2] | ((qhb << (8 - 4)) & 0x300)],
            (long long)iq2s_grid[sb[2 + 4 * wsb + 1] | ((qhb << (8 - 2)) & 0x300)],
            (long long)iq2s_grid[sb[2 + 4 * wsb + 0] | ((qhb << 8) & 0x300)]);
        const __m256i sg = _mm256_set_epi64x((long long)S.k8[sb[34 + 4 * wsb + 3]], (long long)S.k8[sb[34 + 4 * wsb + 2]],
                                             (long long)S.k8[sb[34 + 4 * wsb + 1]], (long long)S.k8[sb[34 + 4 * wsb + 0]]);
        const __m256i d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg)), ones16);
        const int sumi0 = hsum_epi32_4(_mm256_castsi256_si128(d32));
        const int sumi1 = hsum_epi32_4(_mm256_extractf128_si256(d32, 1));
        const int ls0 = sb[74 + wsb] & 0xF, ls1 = sb[74 + wsb] >> 4;
        return (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    }
}

template <int CODE>
void rows_dot_gguf_qact_t(const uint8_t* __restrict__ base, int r0, int nrows, int nsb,
                          const int8_t* __restrict__ qn, const float* __restrict__ d,
                          const SignTables& S, float* __restrict__ out) {
    constexpr int sbb = (CODE == gguf_iq::CODE_IQ3_XXS) ? 98
                      : (CODE == gguf_iq::CODE_IQ3_S)   ? 110
                      : (CODE == gguf_iq::CODE_IQ2_XXS) ? 66
                      : (CODE == gguf_iq::CODE_IQ2_XS)  ? 74
                                                        : 82;
    const size_t rowb = (size_t)nsb * (size_t)sbb;
    const __m256i ones16 = _mm256_set1_epi16(1);

    // Precompute exact non-zero section bitmask once per call (bit 0 = first 32B, bit 1 = second 32B).
    // Skipping a zero 32-weight section is 100% bit-exact: sec_dot(..., 0) == 0, acc + 0.f == acc.
    uint8_t blk_nz[256];
    uint8_t sb_nz[64];
    const bool use_mask = (nsb <= 64);
    if (use_mask) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t sm = 0;
            for (int j = 0; j < 4; ++j) {
                const int idx = s * 4 + j;
                uint8_t bm = 0;
                if (d[idx] != 0.f) {
                    const __m256i qa = _mm256_loadu_si256((const __m256i*)(qn + (size_t)idx * 64));
                    const __m256i qb = _mm256_loadu_si256((const __m256i*)(qn + (size_t)idx * 64 + 32));
                    if (!_mm256_testz_si256(qa, qa)) bm |= 1u;
                    if (!_mm256_testz_si256(qb, qb)) bm |= 2u;
                }
                blk_nz[idx] = bm;
                sm |= bm;
            }
            sb_nz[s] = sm;
        }
    }

    int i = 0;
    for (; i + 3 < nrows; i += 4) {
        const uint8_t* r0p = base + (size_t)(r0 + i + 0) * rowb;
        const uint8_t* r1p = r0p + rowb;
        const uint8_t* r2p = r1p + rowb;
        const uint8_t* r3p = r2p + rowb;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        for (int s = 0; s < nsb; ++s) {
            if (use_mask && sb_nz[s] == 0u) continue;
            const size_t soff = (size_t)s * (size_t)sbb;
            const uint8_t* sb0 = r0p + soff;
            const uint8_t* sb1 = r1p + soff;
            const uint8_t* sb2 = r2p + soff;
            const uint8_t* sb3 = r3p + soff;
            if (s + 1 < nsb) {
                _mm_prefetch((const char*)(sb0 + sbb), _MM_HINT_T0);
                _mm_prefetch((const char*)(sb1 + sbb), _MM_HINT_T0);
                _mm_prefetch((const char*)(sb2 + sbb), _MM_HINT_T0);
                _mm_prefetch((const char*)(sb3 + sbb), _MM_HINT_T0);
            }
            const float dw0 = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb0));
            const float dw1 = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb1));
            const float dw2 = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb2));
            const float dw3 = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb3));
            for (int j = 0; j < 4; ++j) {
                const int idx = s * 4 + j;
                const uint8_t bm = use_mask ? blk_nz[idx] : 3u;
                if (bm == 0u) continue;
                const float dj = d[idx];
                const int64_t bi = (size_t)idx * 64;
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                if (bm & 1u) {
                    const __m256i q8a = _mm256_loadu_si256((const __m256i*)(qn + bi));
                    s0 = sec_dot_t<CODE>(sb0, 2 * j, q8a, ones16, S);
                    s1 = sec_dot_t<CODE>(sb1, 2 * j, q8a, ones16, S);
                    s2 = sec_dot_t<CODE>(sb2, 2 * j, q8a, ones16, S);
                    s3 = sec_dot_t<CODE>(sb3, 2 * j, q8a, ones16, S);
                }
                if (bm & 2u) {
                    const __m256i q8b = _mm256_loadu_si256((const __m256i*)(qn + bi + 32));
                    s0 += sec_dot_t<CODE>(sb0, 2 * j + 1, q8b, ones16, S);
                    s1 += sec_dot_t<CODE>(sb1, 2 * j + 1, q8b, ones16, S);
                    s2 += sec_dot_t<CODE>(sb2, 2 * j + 1, q8b, ones16, S);
                    s3 += sec_dot_t<CODE>(sb3, 2 * j + 1, q8b, ones16, S);
                }
                acc0 += dw0 * dj * (float)s0;
                acc1 += dw1 * dj * (float)s1;
                acc2 += dw2 * dj * (float)s2;
                acc3 += dw3 * dj * (float)s3;
            }
        }
        out[i + 0] = acc0;
        out[i + 1] = acc1;
        out[i + 2] = acc2;
        out[i + 3] = acc3;
    }
    for (; i < nrows; ++i) {
        const uint8_t* row = base + (size_t)(r0 + i) * rowb;
        float acc = 0.f;
        for (int s = 0; s < nsb; ++s) {
            if (use_mask && sb_nz[s] == 0u) continue;
            const uint8_t* sb = row + (size_t)s * (size_t)sbb;
            const float dw = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb));
            for (int j = 0; j < 4; ++j) {
                const int idx = s * 4 + j;
                const uint8_t bm = use_mask ? blk_nz[idx] : 3u;
                if (bm == 0u) continue;
                const int64_t bi = (size_t)idx * 64;
                int sumi = 0;
                if (bm & 1u) sumi += sec_dot_t<CODE>(sb, 2 * j, _mm256_loadu_si256((const __m256i*)(qn + bi)), ones16, S);
                if (bm & 2u) sumi += sec_dot_t<CODE>(sb, 2 * j + 1, _mm256_loadu_si256((const __m256i*)(qn + bi + 32)), ones16, S);
                acc += dw * d[idx] * (float)sumi;
            }
        }
        out[i] = acc;
    }
}

}  // namespace

void rows_dot_q_gguf_avx2(int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                          const QAct& q, float* out) {
    (void)rows;
    (void)x;
    const int nsb = K >> 8;
    const SignTables& S = signs();
    switch (code) {
        case gguf_iq::CODE_IQ3_XXS: rows_dot_gguf_qact_t<gguf_iq::CODE_IQ3_XXS>(base, r0, nrows, nsb, q.qn, q.d, S, out); break;
        case gguf_iq::CODE_IQ3_S:   rows_dot_gguf_qact_t<gguf_iq::CODE_IQ3_S>(base, r0, nrows, nsb, q.qn, q.d, S, out); break;
        case gguf_iq::CODE_IQ2_XXS: rows_dot_gguf_qact_t<gguf_iq::CODE_IQ2_XXS>(base, r0, nrows, nsb, q.qn, q.d, S, out); break;
        case gguf_iq::CODE_IQ2_XS:  rows_dot_gguf_qact_t<gguf_iq::CODE_IQ2_XS>(base, r0, nrows, nsb, q.qn, q.d, S, out); break;
        default:                    rows_dot_gguf_qact_t<gguf_iq::CODE_IQ2_S>(base, r0, nrows, nsb, q.qn, q.d, S, out); break;
    }
}

}  // namespace nemochonk::cpux
