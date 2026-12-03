// src/kernels/cpu/iq_avx2.cpp — Tuned for Ryzen 7 5800X3D (Zen 3 AVX2 + 1-cycle hardware BMI2 _pdep_u32)
// x3d fork round 3 (author-delivered): BMI2 0-load even-parity sign expansion + single-u64 grid reads.
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

// STRATA_AVXVNNI (CMake: the compiler has the AVX-VNNI intrinsics): GCC and Clang compile them only inside functions
// carrying the target attribute; Zen 3 (the x3d reference box) has no AVX-VNNI, so vnni_on() stays false there.
#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if STRATA_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define STRATA_AVXVNNI_FN __attribute__((target("avxvnni")))
#else
#define STRATA_AVXVNNI_FN
#endif
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// Expand 32 sign bits in `m` to 32 bytes of -1 (bit set) / +1 (bit clear) using 1 vpshufb on Zen 3
inline __m256i sgn_vec(uint32_t m) {
    const __m256i bits = _mm256_shuffle_epi8(
        _mm256_set1_epi32((int)m),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

inline __m256i sgn_vec_at(const uint8_t* p) {
    return sgn_vec(u32(p));
}

// Zen 3 BMI2 0-load even-parity sign expander for IQ3_XXS / IQ2_XXS:
// Unpacks four 7-bit sign indices (bits 0..27 of `w`) into 4 bytes via 1-cycle _pdep_u32,
// computes their even-parity 8th bits in parallel (SWAR), and expands to 32 sign bytes without touching L1 load ports.
#if defined(__BMI2__)
inline __m256i even_signs_bmi2(uint32_t w) {
    uint32_t s4 = _pdep_u32(w, 0x7F7F7F7Fu);
    uint32_t p = s4 ^ (s4 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    s4 |= (p & 0x01010101u) << 7;
    return sgn_vec(s4);
}
#endif

inline __m256i sc16(int a, int b) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short)a)),
                                   _mm_set1_epi16((short)b), 1);
}

inline __m256i sc32(int s) { return _mm256_set1_epi16((short)s); }

struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t)(((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
static constexpr EvenSigns even_signs{};

struct HiSpread {
    uint64_t iq3s[256];
    uint64_t iq2s[256];
    constexpr HiSpread() : iq3s{}, iq2s{} {
        for (int h = 0; h < 256; ++h) {
            uint64_t r3 = 0, r2 = 0;
            for (int k = 0; k < 8; ++k) r3 |= (uint64_t)((h >> k) & 1) << (8 * k);
            for (int k = 0; k < 4; ++k) r2 |= (uint64_t)((h >> (2 * k)) & 3) << (8 * k);
            iq3s[h] = r3;
            iq2s[h] = r2;
        }
    }
};
static constexpr HiSpread hi_spread{};

struct ScaleVecs {
    int16_t s32[16][16];
    int16_t s16[256][16];
    constexpr ScaleVecs() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = (int16_t)(2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t)(2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t)(2 * (b >> 4) + 1);
            }
    }
};
static constexpr ScaleVecs scale_vecs{};

inline __m256i scale_vec(const int16_t* lanes) { return _mm256_loadu_si256((const __m256i*)lanes); }

inline void grid_indices(const uint8_t* q, uint64_t hi, uint16_t* sp) {
    _mm_storeu_si128((__m128i*)sp, _mm_unpacklo_epi8(_mm_cvtsi64_si128((long long)u64(q)),
                                                     _mm_cvtsi64_si128((long long)hi)));
}

inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

int prefetch_distance() {
    static const int d = [] {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    return d;
}

inline void rows_ahead(const uint8_t* blk, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*)blk + pf, _MM_HINT_T0);
    _mm_prefetch((const char*)blk + pf + 64, _MM_HINT_T0);
}

template <int TY> struct Fmt32;

template <> struct Fmt32<16> {   // IQ2_XXS
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32(q), w1 = u32(q + 4);
        g = _mm256_set_epi64x((long long)iq2xxs_grid[w0 >> 24], (long long)iq2xxs_grid[(w0 >> 16) & 255],
                              (long long)iq2xxs_grid[(w0 >> 8) & 255], (long long)iq2xxs_grid[w0 & 255]);
#if defined(__BMI2__)
        sgn = even_signs_bmi2(w1);
#else
        sgn = _mm256_set_epi64x((long long)even_signs.v[(w1 >> 21) & 127], (long long)even_signs.v[(w1 >> 14) & 127],
                                (long long)even_signs.v[(w1 >> 7) & 127], (long long)even_signs.v[w1 & 127]);
#endif
        sc = sc32(2 * (int)(w1 >> 28) + 1);
    }
};

template <> struct Fmt32<17> {   // IQ2_XS
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        uint16_t v[8];
        std::memcpy(v, b + 2 + 16 * j, 16);
        const int o = 4 * half;
        g = _mm256_set_epi64x((long long)iq2xs_grid[v[o + 3] & 511], (long long)iq2xs_grid[v[o + 2] & 511],
                              (long long)iq2xs_grid[v[o + 1] & 511], (long long)iq2xs_grid[v[o] & 511]);
        uint32_t s = 0;
        for (int l = 0; l < 4; ++l) s |= (uint32_t)ksigns_iq2xs[v[o + l] >> 9] << (8 * l);
        sgn = sgn_vec(s);
        const uint8_t sb = b[66 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<22> {   // IQ2_S
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        alignas(16) uint16_t sp[8];
        grid_indices(b + 2 + 8 * j + 4 * half, hi_spread.iq2s[b[66 + 2 * j + half]], sp);
        g = _mm256_set_epi64x((long long)iq2s_grid[sp[3]], (long long)iq2s_grid[sp[2]],
                              (long long)iq2s_grid[sp[1]], (long long)iq2s_grid[sp[0]]);
        sgn = sgn_vec_at(b + 2 + 32 + 8 * j + 4 * half);
        sc = scale_vec(scale_vecs.s16[b[74 + 2 * j + half]]);
    }
};

template <> struct Fmt32<18> {   // IQ3_XXS: Zen 3 single-u64 grid index read + BMI2 0-load sign expansion
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint64_t q8 = u64(b + 2 + 16 * j + 8 * half);
        const uint64_t g01 = (uint64_t)iq3xxs_grid[(uint8_t)q8] | ((uint64_t)iq3xxs_grid[(uint8_t)(q8 >> 8)] << 32);
        const uint64_t g23 = (uint64_t)iq3xxs_grid[(uint8_t)(q8 >> 16)] | ((uint64_t)iq3xxs_grid[(uint8_t)(q8 >> 24)] << 32);
        const uint64_t g45 = (uint64_t)iq3xxs_grid[(uint8_t)(q8 >> 32)] | ((uint64_t)iq3xxs_grid[(uint8_t)(q8 >> 40)] << 32);
        const uint64_t g67 = (uint64_t)iq3xxs_grid[(uint8_t)(q8 >> 48)] | ((uint64_t)iq3xxs_grid[(uint8_t)(q8 >> 56)] << 32);
        g = _mm256_set_epi64x((long long)g67, (long long)g45, (long long)g23, (long long)g01);

        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
#if defined(__BMI2__)
        sgn = even_signs_bmi2(w);
#else
        sgn = _mm256_set_epi64x((long long)even_signs.v[(w >> 21) & 127], (long long)even_signs.v[(w >> 14) & 127],
                                (long long)even_signs.v[(w >> 7) & 127], (long long)even_signs.v[w & 127]);
#endif
        sc = scale_vec(scale_vecs.s32[w >> 28]);
    }
};

template <> struct Fmt32<21> {   // IQ3_S
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        alignas(16) uint16_t sp[8];
        grid_indices(q, hi_spread.iq3s[h], sp);
#define G3(k) (int)iq3s_grid[sp[k]]
        g = _mm256_set_epi32(G3(7), G3(6), G3(5), G3(4), G3(3), G3(2), G3(1), G3(0));
#undef G3
        sgn = sgn_vec_at(b + 74 + 8 * j + 4 * half);
        const uint8_t s = b[106 + j];
        sc = scale_vec(scale_vecs.s32[half ? s >> 4 : s & 15]);
    }
};

// Keep Fmt32<118>, <121>, <122> routed to the non-gather Zen 3 implementations so vpgatherdd is never emitted
template <> struct Fmt32<118> : Fmt32<18> {};
template <> struct Fmt32<121> : Fmt32<21> {};
template <> struct Fmt32<122> : Fmt32<22> {};

template <> struct Fmt32<23> {   // IQ4_XS
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const int H = 2 * j + half;
        const __m128i values = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
        const __m128i bits = _mm_loadu_si128((const __m128i*)(b + 8 + 16 * H));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i q4 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)), 1);
        g   = _mm256_sign_epi8(q4, q4);
        sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
        sc = _mm256_set1_epi16((short)(ls - 32));
    }
};

// ---- the row kernels, twice: the AVX2 forms and the AVX-VNNI ones (iq_avx2_rows.inl)
namespace plain {
#define STRATA_ROWS_VNNI 0
#define STRATA_ROWS_FN
#include "iq_avx2_rows.inl"
}  // namespace plain
#if STRATA_AVXVNNI
namespace vnni {
#define STRATA_ROWS_VNNI 1
#define STRATA_ROWS_FN STRATA_AVXVNNI_FN
#include "iq_avx2_rows.inl"
}  // namespace vnni
#endif
bool vnni_on() { return STRATA_AVXVNNI && cpu_avxvnni_ok(); }

}  // namespace

void q8k_quant_avx2(const float* x, void* vy, int64_t k) {
    block_q8_K* y = (block_q8_K*)vy;
    const int64_t nb = k / QK_K;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        float mx = 0.f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 8) {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
            if (msk) {
                const int b = __builtin_ctz((unsigned)msk);
                mx = x[j + b];
                break;
            }
        }
        const float iscale = -127.f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i v[4];
            for (int q = 0; q < 4; ++q) {
                __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__) && !defined(__clang__)
                __asm__("" : "+x"(p));
#endif
                const __m256 t = _mm256_add_ps(p, magic);
                v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
                v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
            }
            for (int q = 0; q < 2; ++q) {
                const __m256i s = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
                y[i].bsums[j / 16 + q] = (int16_t)_mm_cvtsi128_si32(s4);
            }
            const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
            const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
            _mm256_storeu_si256((__m256i*)(y[i].qs + j), p8);
        }
        y[i].d = 1 / iscale;
    }
}

void iq256_gu_rows_exact_one(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* act, float* ff, int r0, int r1) {
    const auto* y = (const block_q8_K*)act;
    if (type == 16) plain::gu_ggml_one<16>(blob, gu_row, up_off, n, y, ff, r0, r1);
    else if (type == 17) plain::gu_ggml_one<17>(blob, gu_row, up_off, n, y, ff, r0, r1);
    else if (type == 18) plain::gu_ggml_one<18>(blob, gu_row, up_off, n, y, ff, r0, r1);
    else if (type == 21) plain::gu_ggml_one<21>(blob, gu_row, up_off, n, y, ff, r0, r1);
    else if (type == 22) plain::gu_ggml_one<22>(blob, gu_row, up_off, n, y, ff, r0, r1);
    else if (type == 23) plain::gu_ggml_one<23>(blob, gu_row, up_off, n, y, ff, r0, r1);
}

int iq256_variant() noexcept { return 0; }
int iq256_variants() noexcept { return 0; }

void iq256_gu_rows_v(int /*variant*/, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1) {
    plain::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
}

void iq256_rows_v(int /*variant*/, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    plain::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
}

void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    plain::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
}

void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    plain::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
}

bool iq256x_supported(int type) noexcept { return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 29; }

void iq256x_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    const int variant = iq256_variant();
    const bool g = (variant & kIq256Gather) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        if (g) vnni::dot_type<true, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        else vnni::dot_type<false, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        return;
    }
#endif
    if (g) plain::dot_type<true, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
    else plain::dot_type<false, true>(type, nt, w, row_bytes, n, act, out, r0, r1);
}

void iq4nl256_down_rows_v(int /*variant*/, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                          float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*)hq[t];
    plain::iq4nl_nt(w, row_bytes, n, y, nt, out, r0, r1);
}

void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    iq4nl256_down_rows_v(0, w, row_bytes, n, hq, nt, out, r0, r1);
}


// Singleton-equivalent down accumulation; legacy/VNNI kernels above keep their order.
namespace {
namespace singleton_iq4nl {

float h2f(uint16_t x) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x)));
}
float hsum(__m256 x) {
    __m128 s = _mm256_extractf128_ps(x, 1);
    s = _mm_add_ps(s, _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
template <int NT>
void rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*)kvalues_iq4nl), mask = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    const int nb = n / QK4_NL;
    for (int r = r0; r < r1; ++r) {
        auto* x = (const block_iq4_nl*)(w + r * row_bytes);
        __m256 even[NT], odd[NT];
        for (int t = 0; t < NT; ++t) {
            even[t] = _mm256_setzero_ps();
            odd[t] = _mm256_setzero_ps();
        }
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const __m128i b0 = _mm_loadu_si128((const __m128i*)x[ib].qs),
                          b1 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
            const __m256i w0 =
                _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(b0, mask))),
                                        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b0, 4), mask)), 1);
            const __m256i w1 =
                _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(b1, mask))),
                                        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), mask)), 1);
            const __m256i a0 = _mm256_sign_epi8(w0, w0), a1 = _mm256_sign_epi8(w1, w1);
            const float d0 = h2f(x[ib].d), d1 = h2f(x[ib + 1].d);
            for (int t = 0; t < NT; ++t) {
                auto* y = (const block_q8_0*)hq[t];
                auto p0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(a0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib].qs), w0)), ones);
                auto p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)y[ib + 1].qs), w1)),
                    ones);
                even[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib].d) * d0), _mm256_cvtepi32_ps(p0), even[t]);
                odd[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib + 1].d) * d1), _mm256_cvtepi32_ps(p1), odd[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            float s = hsum(_mm256_add_ps(even[t], odd[t]));
            if (ib < nb) {
                auto* y = (const block_q8_0*)hq[t];
                int a = 0, b = 0;
                for (int j = 0; j < QK4_NL / 2; ++j) {
                    a += kvalues_iq4nl[x[ib].qs[j] & 15] * y[ib].qs[j];
                    b += kvalues_iq4nl[x[ib].qs[j] >> 4] * y[ib].qs[j + QK4_NL / 2];
                }
                const float d = h2f(y[ib].d) * h2f(x[ib].d);
                s += d * (a + b);
            }
            out[t][r] = s;
        }
    }
}
} // namespace singleton_iq4nl
} // namespace
void iq4nl_reference_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                          int r0, int r1) {
    for (int at = 0; at < nt; at += 4) {
        int k = nt - at < 4 ? nt - at : 4;
        switch (k) {
        case 1:
            singleton_iq4nl::rows<1>(w, row_bytes, n, hq + at, out + at, r0, r1);
            break;
        case 2:
            singleton_iq4nl::rows<2>(w, row_bytes, n, hq + at, out + at, r0, r1);
            break;
        case 3:
            singleton_iq4nl::rows<3>(w, row_bytes, n, hq + at, out + at, r0, r1);
            break;
        case 4:
            singleton_iq4nl::rows<4>(w, row_bytes, n, hq + at, out + at, r0, r1);
            break;
        }
    }
}

} // namespace strata::kernels::cpu
