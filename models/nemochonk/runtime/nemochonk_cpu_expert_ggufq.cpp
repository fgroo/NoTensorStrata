// ncx_cpu_expert_ggufq.cpp - AVX2+FMA+F16C int8-activation dots for the GGUF IQ expert codes (compiled with
// -mavx2 -mfma -mf16c, called only after a runtime CPU check; the scalar fp32 path stays the fallback).
//
// These are the GGUF branches of the family's RowsDotQFn int8 entry points (rows_dot_q_avx2 here, the AVX-512
// VNNI tier in ncx_cpu_expert_ggufq_avx512.cpp): activations are the pool's QAct per-64 blocks (quant_act:
// d = amax/127 fp32, q = trunc(x*127/amax +- 0.5) half away from zero, qn natural order), the WEIGHT side is the
// GPU EXPDEC kernels' integer spec (ncx_gguf_iq.hpp dot_*_sb_q8, commit dc0ed90a3) 1:1, which is also the
// structure of llama.cpp's upstream AVX2 IQ vec_dots (keven signs applied to the activation side via
// sign_epi8, unsigned grid bytes through maddubs, per-section (2ls+1) folding):
//   - grid entries are gathered (8 x u32 for the IQ3 codes, 4 x u64 for the IQ2 codes) into one __m256i "q2",
//     bytes in weight order, left UNSIGNED (lane k = the grid entry of weights 8k..8k+7 -> q2 bytes 8k..8k+7);
//   - the sign fields (ksigns_iq2xs parity-tricked 7-bit fields, or raw bytes for IQ3_S/IQ2_S) expand to +-1
//     byte patterns and are applied to the ACTIVATION side with _mm256_sign_epi8, the ggml AVX2 device-form
//     equivalent of apply_signs_nib_pos ((grid ^ m) + b per byte; grid bytes <= 62 so u8*s8 maddubs pair sums
//     <= 2*62*127 stay far from saturation);
//   - _mm256_maddubs_epi16 + _mm256_madd_epi16 accumulate the same int32 sumi the dp4a chain produces;
//   - the per-section scale is the GPU's exact integer form (see each case); one 64-weight QAct block per pass:
//     acc += dw * d64 * (sumi_section(2j) + sumi_section(2j+1)) in float, superblock-major.
// Weights are unchanged from the bit-exact host dequantizer (dequant_sb_host): only the summation differs
// (int8 activations with per-64 scales), which the numerics self-check quantifies.
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#define NCX_GGUF_IQ_HOST_ONLY
#include "nemochonk_gguf_iq.hpp"

#include "nemochonk_cpu_expert_ggufq.hpp"

#include <immintrin.h>

namespace nemochonk::cpux {

namespace {

// ---- small helpers ----

inline int hsum_epi32_8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extractf128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));  // (s0+s2, s1+s3, ...)
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));  // fold to lane 0
    return _mm_cvtsi128_si32(s);
}

inline int hsum_epi32_4(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// Sign tables: 8 sign bytes (+-1) per field, applied with sign_epi8 to the activation block.
//   k7[v]: the 7-bit fields through ksigns_iq2xs (which carries the parity trick, i.e. ggml's keven_signs_q2xs
//          and the device code's v ^ (popc(v)&1)<<7 expansion).
//   k8[v]: raw 8-bit sign bytes (IQ3_S / IQ2_S store a full byte per 8 weights).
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

// ---- per-section integer dots (sb = superblock base, wsb = section 0..7, q8v = the 32 activation bytes) ----
// Each returns the section sumi AFTER the code's exact integer scale form (the device formulas).

// IQ3_XXS: aux32 = 4x7-bit sign fields + 4-bit scale; sumi = (ls*sumi + sumi/2)/2  (= trunc((2ls+1)*sumi/4)).
inline int sec_iq3xxs(const uint8_t* sb, int wsb, const __m256i q8v, const SignTables& S) {
    const uint32_t aux = gguf_iq::ld_u32_le(sb + 66 + 4 * wsb);
    const uint8_t* qs = sb + 2 + 8 * wsb;
    const __m256i q2 = _mm256_set_epi32((int)iq3xxs_grid[qs[7]], (int)iq3xxs_grid[qs[6]], (int)iq3xxs_grid[qs[5]],
                                        (int)iq3xxs_grid[qs[4]], (int)iq3xxs_grid[qs[3]], (int)iq3xxs_grid[qs[2]],
                                        (int)iq3xxs_grid[qs[1]], (int)iq3xxs_grid[qs[0]]);
    const __m256i sg = _mm256_set_epi64x((long long)S.k7[(aux >> 21) & 127], (long long)S.k7[(aux >> 14) & 127],
                                         (long long)S.k7[(aux >> 7) & 127], (long long)S.k7[aux & 127]);
    const __m256i d16 = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg));
    const int sumi = hsum_epi32_8(_mm256_madd_epi16(d16, _mm256_set1_epi16(1)));
    const int ls = (int)(aux >> 28);
    return (ls * sumi + sumi / 2) / 2;
}

// IQ3_S: qh bit 8 joins the grid index (lane k of the section: qs[k] | ((qhb << (8-k)) & 0x100) - the device's
// i1 = qs[2l] | ((qhb << (8-2l)) & 0x100) for even lanes, i2 = qs[2l+1] | ((qhb << (7-2l)) & 0x100) for odd ones),
// full sign byte per group, ls = 1 + 2*scale nibble, plain sumi*ls.
inline int sec_iq3s(const uint8_t* sb, int wsb, const __m256i q8v, const SignTables& S) {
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
    const int sumi = hsum_epi32_8(_mm256_madd_epi16(d16, _mm256_set1_epi16(1)));
    const int ls = 1 + 2 * ((wsb & 1) ? (scb >> 4) : (scb & 0xF));
    return sumi * ls;
}

// IQ2_XXS: aux0 = 4 grid index bytes, aux1 = 4x7-bit signs + 4-bit scale; ls = (aux1>>27)|1, sumi*ls/8.
inline int sec_iq2xxs(const uint8_t* sb, int wsb, const __m256i q8v, const SignTables& S) {
    const uint32_t aux0 = gguf_iq::ld_u32_le(sb + 2 + 8 * wsb);
    const uint32_t aux1 = gguf_iq::ld_u32_le(sb + 2 + 8 * wsb + 4);
    const __m256i q2 = _mm256_set_epi64x((long long)iq2xxs_grid[(aux0 >> 24) & 0xFF], (long long)iq2xxs_grid[(aux0 >> 16) & 0xFF],
                                         (long long)iq2xxs_grid[(aux0 >> 8) & 0xFF], (long long)iq2xxs_grid[aux0 & 0xFF]);
    const __m256i sg = _mm256_set_epi64x((long long)S.k7[(aux1 >> 21) & 127], (long long)S.k7[(aux1 >> 14) & 127],
                                         (long long)S.k7[(aux1 >> 7) & 127], (long long)S.k7[aux1 & 127]);
    const __m256i d16 = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg));
    const int sumi = hsum_epi32_8(_mm256_madd_epi16(d16, _mm256_set1_epi16(1)));
    const int ls = (int)((aux1 >> 27) | 1u);
    return sumi * ls / 8;
}

// IQ2_XS: 2-byte qv per group (9-bit grid index + 7-bit sign field), scale byte lo nibble = section halves
// 0..1, hi = 2..3; the device form (sumi0*ls0 + sumi1*ls1 + (sumi0+sumi1)/2)/4.
inline int sec_iq2xs(const uint8_t* sb, int wsb, const __m256i q8v, const SignTables& S) {
    const __m256i q2 = _mm256_set_epi64x(
        (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 6) & 511u],
        (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 4) & 511u],
        (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 2) & 511u],
        (long long)iq2xs_grid[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 0) & 511u]);
    const __m256i sg = _mm256_set_epi64x(
        (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 6) >> 9], (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 4) >> 9],
        (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 2) >> 9], (long long)S.k7[gguf_iq::ld_u16_le(sb + 2 + 8 * wsb + 0) >> 9]);
    const __m256i d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg)), _mm256_set1_epi16(1));
    const int sumi0 = hsum_epi32_4(_mm256_castsi256_si128(d32));         // groups 0..1 (d32 lanes 0..3)
    const int sumi1 = hsum_epi32_4(_mm256_extractf128_si256(d32, 1));    // groups 2..3 (d32 lanes 4..7)
    const int ls0 = sb[66 + wsb] & 0xF, ls1 = sb[66 + wsb] >> 4;
    return (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
}

// IQ2_S: 1 index byte + qh bits 8..9 per group, full sign byte per group, the IQ2_XS scale form.
inline int sec_iq2s(const uint8_t* sb, int wsb, const __m256i q8v, const SignTables& S) {
    const uint8_t qhb = sb[66 + wsb];
    const __m256i q2 = _mm256_set_epi64x(
        (long long)iq2s_grid[sb[2 + 4 * wsb + 3] | ((qhb << (8 - 6)) & 0x300)],
        (long long)iq2s_grid[sb[2 + 4 * wsb + 2] | ((qhb << (8 - 4)) & 0x300)],
        (long long)iq2s_grid[sb[2 + 4 * wsb + 1] | ((qhb << (8 - 2)) & 0x300)],
        (long long)iq2s_grid[sb[2 + 4 * wsb + 0] | ((qhb << 8) & 0x300)]);
    const __m256i sg = _mm256_set_epi64x((long long)S.k8[sb[34 + 4 * wsb + 3]], (long long)S.k8[sb[34 + 4 * wsb + 2]],
                                         (long long)S.k8[sb[34 + 4 * wsb + 1]], (long long)S.k8[sb[34 + 4 * wsb + 0]]);
    const __m256i d32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8v, sg)), _mm256_set1_epi16(1));
    const int sumi0 = hsum_epi32_4(_mm256_castsi256_si128(d32));
    const int sumi1 = hsum_epi32_4(_mm256_extractf128_si256(d32, 1));
    const int ls0 = sb[74 + wsb] & 0xF, ls1 = sb[74 + wsb] >> 4;
    return (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
}

inline int sec_dot(int code, const uint8_t* sb, int wsb, const __m256i q8v, const SignTables& S) {
    switch (code) {
        case gguf_iq::CODE_IQ3_XXS: return sec_iq3xxs(sb, wsb, q8v, S);
        case gguf_iq::CODE_IQ3_S:   return sec_iq3s(sb, wsb, q8v, S);
        case gguf_iq::CODE_IQ2_XXS: return sec_iq2xxs(sb, wsb, q8v, S);
        case gguf_iq::CODE_IQ2_XS:  return sec_iq2xs(sb, wsb, q8v, S);
        default:                    return sec_iq2s(sb, wsb, q8v, S);
    }
}

// ---- one row over QAct per-64 blocks: nsb superblocks x 4 x 64, device order ----

float row_dot_gguf_qact(int code, const uint8_t* row, int nsb, const int8_t* qn, const float* d, const SignTables& S) {
    const int sbb = gguf_iq::gguf_sb_bytes(code);
    float acc = 0.f;
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = row + (size_t)s * (size_t)sbb;
        const float dw = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb));
        for (int j = 0; j < 4; ++j) {  // two 32-weight sections per QAct 64-block
            const int64_t bi = (size_t)(s * 4 + j) * 64;
            const __m256i q8a = _mm256_loadu_si256((const __m256i*)(qn + bi));
            const __m256i q8b = _mm256_loadu_si256((const __m256i*)(qn + bi + 32));
            const int sumi = sec_dot(code, sb, 2 * j, q8a, S) + sec_dot(code, sb, 2 * j + 1, q8b, S);
            acc += dw * d[s * 4 + j] * (float)sumi;
        }
    }
    return acc;
}

}  // namespace

void rows_dot_q_gguf_avx2(int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                          const QAct& q, float* out) {
    (void)rows;  // row geometry comes from base/r0/K (same as the scalar GGUF path); kept for RowsDotQFn shape
    (void)x;     // the dots consume the quantized activations, not float x
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * (size_t)gguf_iq::gguf_sb_bytes(code);
    const SignTables& S = signs();
    for (int i = 0; i < nrows; ++i)
        out[i] = row_dot_gguf_qact(code, base + (size_t)(r0 + i) * rowb, nsb, q.qn, q.d, S);
}

}  // namespace nemochonk::cpux
