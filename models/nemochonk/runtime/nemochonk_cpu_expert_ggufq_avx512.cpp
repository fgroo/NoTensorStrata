// ncx_cpu_expert_ggufq_avx512.cpp - AVX-512 VNNI+VBMI int8-activation dots for the GGUF IQ expert codes
// (compiled with -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi, called only after a
// runtime cpu_has("avx512vnni") check - the same guard llama.cpp PR #33331 uses; the fork's AVX-512 branch of
// the RowsDotQFn contract, alongside rows_dot_q_avx512vnni's native kernels).
//
// Port of llama.cpp PR #33331 ("ggml-cpu: add AVX-512 VBMI/VNNI vec_dot for IQ2 and IQ3 types"): the helpers,
// tables and integer forms below are the PR's VERBATIM (fetched byte-exact from the PR head
// r4c00nmumbling/llama.cpp@019b57a4, ggml/src/ggml-cpu/arch/x86/quants.c; names kept). The ONE documented
// adaptation: activations are the pool's QAct per-64 blocks (like the AVX2 tier) instead of upstream's q8_K
// per-256 scale, so the PR's per-superblock float fold (d * fold(sumi1+sumi2), one y[i].d scale) becomes a
// per-64 fold (dw * d64[qk] * fold(sumi of the 64-weight quarter)) - the weight-side integer expressions are
// untouched. Upstream's per-code final constants (0.125 for the IQ2 trio and IQ3_XXS... 0.25 for IQ3_XXS, none
// for IQ3_S) and per-superblock loop bodies are kept. The sign side (keven parity expansion / raw sign bytes)
// applies to the activation bytes exactly as upstream.
//
// Verification: compile-verified here (GCC; the PR's intrinsics are MSVC-supported for the /arch:AVX512 build);
// logic-verified through the PR's own bit-identity-to-AVX2 claim plus this fork's shared integer spec; silicon
// (Zen4/5, Ice/Tiger-Lake) is a future run - this box (5800X3D) has no AVX-512.
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#define NCX_GGUF_IQ_HOST_ONLY
#include "nemochonk_gguf_iq.hpp"

#include "nemochonk_cpu_expert_ggufq.hpp"

#include <immintrin.h>

namespace nemochonk::cpux {

namespace {

// ---- PR #33331 helpers + tables, verbatim ----

#if defined(__GNUC__)
#define GGML_IQ512_KEEP_IN_MEMORY(buf) __asm__ __volatile__("" : : "r"(buf) : "memory")
#else
#define GGML_IQ512_KEEP_IN_MEMORY(buf)
#endif

static inline __m256i ggml_iq512_fold(const __m512i acc) {
    return _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
}

static inline __m512i ggml_iq512_even_signs(const __m512i g, const __m512i ptab) {
    const __m512i par = _mm512_xor_si512(_mm512_permutexvar_epi8(g, ptab), _mm512_add_epi8(g, g));
    return _mm512_ternarylogic_epi32(g, par, _mm512_set1_epi8((char)0x80), 0xd8); // bit 7 from par, bits 0..6 from g
}

static const uint8_t ggml_iq512_parity6[64] = {
    0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80,
    0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80,
    0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
};

static const uint16_t ggml_iq512_sc_qw[4][32] = {
    { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,  4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 },
    { 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12 },
    {16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16, 20,20,20,20,20,20,20,20,20,20,20,20,20,20,20,20 },
    {24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24, 28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28 },
};

static const uint16_t ggml_iq512_sc_16[4][32] = {
    { 0,0,0,0,0,0,0,0, 8, 8, 8, 8, 8, 8, 8, 8, 1,1,1,1,1,1,1,1,  9, 9, 9, 9, 9, 9, 9, 9 },
    { 2,2,2,2,2,2,2,2,10,10,10,10,10,10,10,10, 3,3,3,3,3,3,3,3, 11,11,11,11,11,11,11,11 },
    { 4,4,4,4,4,4,4,4,12,12,12,12,12,12,12,12, 5,5,5,5,5,5,5,5, 13,13,13,13,13,13,13,13 },
    { 6,6,6,6,6,6,6,6,14,14,14,14,14,14,14,14, 7,7,7,7,7,7,7,7, 15,15,15,15,15,15,15,15 },
};

static inline __m512i ggml_iq512_scales_16(const uint8_t * scales) {
    uint64_t aux64;
    memcpy(&aux64, scales, 8);
    const __m128i s8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x(aux64 >> 4, aux64), _mm_set1_epi8(0xf)), 1), _mm_set1_epi8(1));
    return _mm512_castsi128_si512(s8);
}

static inline __m512i ggml_iq512_grid_iq2_xxs(const uint8_t * q) {
    return _mm512_set_epi64(iq2xxs_grid[q[11]], iq2xxs_grid[q[10]], iq2xxs_grid[q[9]], iq2xxs_grid[q[8]],
                            iq2xxs_grid[q[3]],  iq2xxs_grid[q[2]],  iq2xxs_grid[q[1]], iq2xxs_grid[q[0]]);
}

static inline __m512i ggml_iq512_grid_iq2_xs(const uint16_t * q) {
    return _mm512_set_epi64(iq2xs_grid[q[7] & 511], iq2xs_grid[q[6] & 511], iq2xs_grid[q[5] & 511], iq2xs_grid[q[4] & 511],
                            iq2xs_grid[q[3] & 511], iq2xs_grid[q[2] & 511], iq2xs_grid[q[1] & 511], iq2xs_grid[q[0] & 511]);
}

static inline __m512i ggml_iq512_grid_iq2_s(const uint8_t * qs, const uint8_t * qh) {
    return _mm512_set_epi64(iq2s_grid[qs[7] | ((qh[1] << 2) & 0x300)], iq2s_grid[qs[6] | ((qh[1] << 4) & 0x300)],
                            iq2s_grid[qs[5] | ((qh[1] << 6) & 0x300)], iq2s_grid[qs[4] | ((qh[1] << 8) & 0x300)],
                            iq2s_grid[qs[3] | ((qh[0] << 2) & 0x300)], iq2s_grid[qs[2] | ((qh[0] << 4) & 0x300)],
                            iq2s_grid[qs[1] | ((qh[0] << 6) & 0x300)], iq2s_grid[qs[0] | ((qh[0] << 8) & 0x300)]);
}

static const uint8_t k_compact[64] = { // bytes 0..3 of every qword -> 32 contiguous bytes
         0, 1, 2, 3,  8, 9,10,11, 16,17,18,19, 24,25,26,27, 32,33,34,35, 40,41,42,43, 48,49,50,51, 56,57,58,59,
         0, 1, 2, 3,  8, 9,10,11, 16,17,18,19, 24,25,26,27, 32,33,34,35, 40,41,42,43, 48,49,50,51, 56,57,58,59,
    };

static const uint8_t k_code_lo[256] = {
        0x00, 0x02, 0x04, 0x11, 0x13, 0x17, 0x20, 0x22, 0x31, 0x42, 0x73, 0x75, 0x01, 0x03, 0x10, 0x12,
        0x21, 0x25, 0x30, 0x32, 0x41, 0x54, 0x70, 0x00, 0x02, 0x04, 0x11, 0x20, 0x22, 0x31, 0x33, 0x37,
        0x51, 0x57, 0x75, 0x01, 0x07, 0x10, 0x12, 0x25, 0x70, 0x13, 0x37, 0x44, 0x57, 0x73, 0x75, 0x01,
        0x07, 0x32, 0x52, 0x35, 0x64, 0x10, 0x14, 0x16, 0x43, 0x61, 0x01, 0x03, 0x10, 0x12, 0x21, 0x23,
        0x30, 0x32, 0x34, 0x47, 0x50, 0x00, 0x02, 0x11, 0x20, 0x22, 0x01, 0x03, 0x10, 0x12, 0x21, 0x30,
        0x72, 0x00, 0x02, 0x20, 0x31, 0x46, 0x66, 0x01, 0x05, 0x50, 0x20, 0x24, 0x46, 0x71, 0x05, 0x22,
        0x40, 0x00, 0x02, 0x11, 0x13, 0x20, 0x22, 0x26, 0x31, 0x42, 0x01, 0x03, 0x05, 0x10, 0x12, 0x21,
        0x30, 0x63, 0x67, 0x70, 0x00, 0x02, 0x11, 0x17, 0x20, 0x22, 0x37, 0x40, 0x55, 0x01, 0x10, 0x14,
        0x70, 0x74, 0x35, 0x53, 0x03, 0x27, 0x41, 0x74, 0x01, 0x03, 0x16, 0x45, 0x01, 0x10, 0x12, 0x21,
        0x23, 0x50, 0x65, 0x72, 0x00, 0x02, 0x20, 0x31, 0x44, 0x46, 0x01, 0x03, 0x10, 0x25, 0x52, 0x72,
        0x11, 0x33, 0x30, 0x47, 0x72, 0x00, 0x06, 0x22, 0x55, 0x14, 0x36, 0x63, 0x33, 0x60, 0x04, 0x17,
        0x35, 0x37, 0x53, 0x57, 0x74, 0x20, 0x37, 0x40, 0x60, 0x66, 0x07, 0x45, 0x04, 0x51, 0x64, 0x25,
        0x43, 0x70, 0x05, 0x10, 0x12, 0x30, 0x12, 0x41, 0x70, 0x00, 0x06, 0x26, 0x55, 0x14, 0x32, 0x72,
        0x02, 0x53, 0x10, 0x23, 0x27, 0x72, 0x02, 0x31, 0x50, 0x24, 0x42, 0x24, 0x44, 0x46, 0x64, 0x21,
        0x61, 0x17, 0x64, 0x30, 0x36, 0x44, 0x05, 0x52, 0x33, 0x03, 0x21, 0x03, 0x05, 0x07, 0x10, 0x32,
        0x52, 0x26, 0x40, 0x12, 0x45, 0x52, 0x00, 0x15, 0x33, 0x60, 0x21, 0x41, 0x00, 0x02, 0x24, 0x30,
    };

static const uint8_t k_code_hi[256] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x05,
        0x05, 0x05, 0x05, 0x06, 0x06, 0x07, 0x07, 0x07, 0x07, 0x07, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
        0x10, 0x10, 0x10, 0x10, 0x10, 0x11, 0x11, 0x11, 0x11, 0x11, 0x12, 0x12, 0x12, 0x12, 0x12, 0x12,
        0x12, 0x13, 0x13, 0x13, 0x13, 0x13, 0x13, 0x14, 0x14, 0x14, 0x15, 0x15, 0x15, 0x15, 0x16, 0x17,
        0x17, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x21, 0x21, 0x21, 0x21, 0x21, 0x21,
        0x21, 0x21, 0x21, 0x21, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x23, 0x23, 0x23,
        0x23, 0x23, 0x24, 0x24, 0x25, 0x25, 0x25, 0x25, 0x27, 0x27, 0x27, 0x27, 0x30, 0x30, 0x30, 0x30,
        0x30, 0x30, 0x30, 0x30, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
        0x33, 0x33, 0x34, 0x34, 0x34, 0x35, 0x35, 0x35, 0x35, 0x36, 0x36, 0x36, 0x37, 0x37, 0x40, 0x40,
        0x40, 0x40, 0x40, 0x40, 0x41, 0x42, 0x42, 0x42, 0x42, 0x42, 0x43, 0x43, 0x44, 0x44, 0x44, 0x45,
        0x45, 0x45, 0x47, 0x47, 0x47, 0x47, 0x50, 0x50, 0x50, 0x51, 0x51, 0x51, 0x51, 0x52, 0x52, 0x52,
        0x53, 0x53, 0x54, 0x54, 0x54, 0x54, 0x55, 0x55, 0x56, 0x57, 0x57, 0x60, 0x60, 0x60, 0x60, 0x61,
        0x61, 0x62, 0x62, 0x63, 0x63, 0x64, 0x65, 0x65, 0x66, 0x67, 0x67, 0x70, 0x70, 0x70, 0x70, 0x70,
        0x70, 0x71, 0x71, 0x72, 0x72, 0x72, 0x73, 0x73, 0x73, 0x73, 0x74, 0x74, 0x75, 0x75, 0x75, 0x76,
    };

static const uint8_t k_level[64] = { // level index (bits 0..2) -> grid value
        4, 12, 20, 28, 36, 44, 52, 62, 4, 12, 20, 28, 36, 44, 52, 62, 4, 12, 20, 28, 36, 44, 52, 62, 4, 12, 20, 28, 36, 44, 52, 62,
        4, 12, 20, 28, 36, 44, 52, 62, 4, 12, 20, 28, 36, 44, 52, 62, 4, 12, 20, 28, 36, 44, 52, 62, 4, 12, 20, 28, 36, 44, 52, 62,
    };

static const uint8_t k_place[2][64] = {
        {  0,  0, 32, 32,  1,  1, 33, 33,  2,  2, 34, 34,  3,  3, 35, 35,  4,  4, 36, 36,  5,  5, 37, 37,  6,  6, 38, 38,  7,  7, 39, 39,
           8,  8, 40, 40,  9,  9, 41, 41, 10, 10, 42, 42, 11, 11, 43, 43, 12, 12, 44, 44, 13, 13, 45, 45, 14, 14, 46, 46, 15, 15, 47, 47 },
        { 16, 16, 48, 48, 17, 17, 49, 49, 18, 18, 50, 50, 19, 19, 51, 51, 20, 20, 52, 52, 21, 21, 53, 53, 22, 22, 54, 54, 23, 23, 55, 55,
          24, 24, 56, 56, 25, 25, 57, 57, 26, 26, 58, 58, 27, 27, 59, 59, 28, 28, 60, 60, 29, 29, 61, 61, 30, 30, 62, 62, 31, 31, 63, 63 },
    };

static const uint8_t k_code_lo512[512] = {
        0x11, 0x13, 0x15, 0x1b, 0x1f, 0x31, 0x33, 0x35, 0x39, 0x3d, 0x51, 0x53, 0x5b, 0x77, 0x91, 0x95,
        0x9b, 0x9f, 0xb3, 0xb7, 0xd1, 0xd5, 0xf3, 0xf9, 0xff, 0x11, 0x13, 0x15, 0x19, 0x31, 0x33, 0x3b,
        0x51, 0x57, 0x5f, 0x73, 0x7b, 0x99, 0xd3, 0xdb, 0xf5, 0x11, 0x13, 0x1b, 0x1f, 0x31, 0x37, 0x3d,
        0x53, 0x5b, 0x71, 0x79, 0x95, 0x9b, 0x9f, 0xb3, 0xb7, 0xf1, 0xf7, 0x17, 0x33, 0x3b, 0x51, 0x55,
        0x73, 0x77, 0x7d, 0x99, 0xb1, 0xb5, 0xdf, 0xf3, 0xfb, 0x11, 0x37, 0x3f, 0x53, 0x59, 0x75, 0x91,
        0x97, 0xb3, 0xf1, 0x15, 0x19, 0x51, 0x55, 0x5d, 0x77, 0x93, 0x9b, 0x9f, 0xdd, 0xf7, 0x1d, 0x33,
        0x37, 0x73, 0xb5, 0xf3, 0x11, 0x15, 0x19, 0x51, 0x55, 0x5d, 0x77, 0xb1, 0xb9, 0x11, 0x13, 0x15,
        0x19, 0x31, 0x33, 0x37, 0x3b, 0x3f, 0x51, 0x55, 0x73, 0x79, 0x7d, 0xb9, 0xbd, 0xd3, 0xf5, 0x11,
        0x13, 0x17, 0x1d, 0x31, 0x39, 0x53, 0x71, 0x77, 0x93, 0xb1, 0xb5, 0xf1, 0xfd, 0x11, 0x35, 0x3b,
        0x3f, 0x51, 0x59, 0x75, 0x91, 0x97, 0xbb, 0xd1, 0xf5, 0x13, 0x19, 0x1f, 0x31, 0x37, 0x53, 0x5f,
        0x71, 0x79, 0x93, 0xd5, 0xf1, 0x17, 0x1b, 0x35, 0x39, 0x73, 0x77, 0x95, 0x9d, 0xb1, 0xb9, 0x13,
        0x31, 0x37, 0x53, 0x71, 0x75, 0xb3, 0x51, 0x59, 0x5f, 0x99, 0x9d, 0x13, 0x17, 0x31, 0x35, 0x53,
        0x7b, 0x93, 0xd5, 0xf1, 0x11, 0x13, 0x17, 0x1b, 0x1f, 0x31, 0x35, 0x39, 0x3d, 0x53, 0x57, 0x5f,
        0x71, 0x75, 0x93, 0x97, 0x9b, 0xb1, 0xb5, 0xdf, 0xf1, 0xf7, 0xfb, 0x11, 0x15, 0x31, 0x37, 0x3f,
        0x55, 0x5b, 0x73, 0x79, 0x95, 0xb3, 0x13, 0x19, 0x1f, 0x53, 0x57, 0x71, 0x7f, 0x93, 0xb7, 0xbf,
        0xf3, 0xf9, 0x11, 0x15, 0x1b, 0x33, 0x55, 0x59, 0x73, 0x77, 0x95, 0xb1, 0xdd, 0x13, 0x1f, 0x51,
        0x57, 0x75, 0x7b, 0x93, 0xf5, 0xfb, 0x19, 0x33, 0x55, 0x7f, 0x91, 0xb7, 0xf1, 0x11, 0x15, 0x1f,
        0x53, 0xbb, 0xd3, 0x1b, 0x33, 0x5d, 0x71, 0x97, 0xb1, 0x15, 0x33, 0x37, 0x3b, 0x3f, 0x55, 0x73,
        0x77, 0x7b, 0x95, 0x99, 0x9f, 0xb3, 0xd7, 0xf3, 0x13, 0x17, 0x1b, 0x39, 0x53, 0x57, 0x91, 0xd1,
        0xf5, 0xfd, 0x11, 0x35, 0x51, 0x75, 0x79, 0xb1, 0x13, 0x31, 0x39, 0x53, 0x57, 0x5f, 0x71, 0x93,
        0x97, 0x9f, 0xbb, 0xf7, 0x17, 0x33, 0x3d, 0x55, 0x73, 0xb5, 0xd1, 0xd9, 0x13, 0x31, 0x35, 0x5b,
        0x75, 0x99, 0xbd, 0xf7, 0x3d, 0x93, 0x13, 0x17, 0x51, 0x55, 0x7b, 0x11, 0x19, 0x35, 0x51, 0x59,
        0x5f, 0x75, 0x93, 0xb1, 0xf1, 0x15, 0x1f, 0x33, 0x37, 0x55, 0x71, 0x7b, 0x97, 0xb3, 0xbb, 0x13,
        0x17, 0x31, 0x3b, 0x53, 0x77, 0x91, 0xbf, 0xd5, 0xf1, 0x19, 0x33, 0x37, 0x51, 0x55, 0x73, 0x7b,
        0x11, 0x15, 0x59, 0x7f, 0x91, 0xf3, 0x1b, 0x1f, 0x53, 0xd5, 0x37, 0x79, 0xd1, 0x31, 0x3b, 0x71,
        0x97, 0xb3, 0x15, 0x31, 0x39, 0x55, 0x91, 0x99, 0x9f, 0xb5, 0xdd, 0xf9, 0x13, 0x17, 0x1b, 0x35,
        0x53, 0x75, 0xf5, 0x11, 0x33, 0x57, 0x71, 0x7d, 0xb7, 0x15, 0x1f, 0x31, 0x5f, 0x99, 0xb3, 0xdb,
        0xf7, 0x13, 0x19, 0x51, 0x75, 0x9d, 0x35, 0x5d, 0xb3, 0xb7, 0x95, 0x15, 0x19, 0x55, 0x33, 0x37,
        0x3b, 0x73, 0x77, 0xd1, 0x11, 0x51, 0x5f, 0xd9, 0x35, 0x79, 0x95, 0xbb, 0xd5, 0xf1, 0x11, 0x39,
        0x53, 0x91, 0x5b, 0x97, 0xd5, 0x11, 0x17, 0x79, 0xd1, 0x1b, 0x91, 0x33, 0x37, 0x11, 0x19, 0x1f,
        0x51, 0x55, 0x7d, 0x91, 0xb9, 0xd5, 0x15, 0x33, 0x59, 0x97, 0x9b, 0x13, 0x19, 0x31, 0x3d, 0x53,
        0x71, 0xb3, 0x15, 0x75, 0x7b, 0xb7, 0x13, 0x1b, 0x37, 0x51, 0xb1, 0x55, 0x95, 0x15, 0x73, 0x11,
    };

static const uint8_t k_code_hi512[512] = {
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x13, 0x13, 0x13, 0x13, 0x13, 0x13,
        0x13, 0x13, 0x13, 0x13, 0x13, 0x13, 0x13, 0x13, 0x13, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15,
        0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x17, 0x17, 0x17, 0x17, 0x17,
        0x17, 0x17, 0x17, 0x17, 0x17, 0x17, 0x17, 0x17, 0x17, 0x19, 0x19, 0x19, 0x19, 0x19, 0x19, 0x19,
        0x19, 0x19, 0x19, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1d, 0x1d,
        0x1d, 0x1d, 0x1d, 0x1d, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x31, 0x31, 0x31,
        0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x33,
        0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x35, 0x35, 0x35,
        0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37,
        0x37, 0x37, 0x37, 0x37, 0x37, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x3b,
        0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f,
        0x3f, 0x3f, 0x3f, 0x3f, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51,
        0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x51, 0x53, 0x53, 0x53, 0x53, 0x53,
        0x53, 0x53, 0x53, 0x53, 0x53, 0x53, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55,
        0x55, 0x55, 0x57, 0x57, 0x57, 0x57, 0x57, 0x57, 0x57, 0x57, 0x57, 0x57, 0x57, 0x59, 0x59, 0x59,
        0x59, 0x59, 0x59, 0x59, 0x59, 0x59, 0x5b, 0x5b, 0x5b, 0x5b, 0x5b, 0x5b, 0x5b, 0x5d, 0x5d, 0x5d,
        0x5d, 0x5d, 0x5d, 0x5f, 0x5f, 0x5f, 0x5f, 0x5f, 0x5f, 0x71, 0x71, 0x71, 0x71, 0x71, 0x71, 0x71,
        0x71, 0x71, 0x71, 0x71, 0x71, 0x71, 0x71, 0x71, 0x73, 0x73, 0x73, 0x73, 0x73, 0x73, 0x73, 0x73,
        0x73, 0x73, 0x75, 0x75, 0x75, 0x75, 0x75, 0x75, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77,
        0x77, 0x77, 0x77, 0x77, 0x79, 0x79, 0x79, 0x79, 0x79, 0x79, 0x79, 0x79, 0x7b, 0x7b, 0x7b, 0x7b,
        0x7b, 0x7b, 0x7b, 0x7b, 0x7d, 0x7d, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x91, 0x91, 0x91, 0x91, 0x91,
        0x91, 0x91, 0x91, 0x91, 0x91, 0x93, 0x93, 0x93, 0x93, 0x93, 0x93, 0x93, 0x93, 0x93, 0x93, 0x95,
        0x95, 0x95, 0x95, 0x95, 0x95, 0x95, 0x95, 0x95, 0x95, 0x97, 0x97, 0x97, 0x97, 0x97, 0x97, 0x97,
        0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x9b, 0x9b, 0x9b, 0x9b, 0x9d, 0x9d, 0x9d, 0x9f, 0x9f, 0x9f,
        0x9f, 0x9f, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb3, 0xb3, 0xb3, 0xb3,
        0xb3, 0xb3, 0xb3, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7,
        0xb7, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xbb, 0xbb, 0xbb, 0xbb, 0xbd, 0xbf, 0xbf, 0xbf, 0xd1, 0xd1,
        0xd1, 0xd1, 0xd1, 0xd1, 0xd3, 0xd3, 0xd3, 0xd3, 0xd5, 0xd5, 0xd5, 0xd5, 0xd5, 0xd5, 0xd7, 0xd7,
        0xd7, 0xd7, 0xd9, 0xd9, 0xd9, 0xdb, 0xdb, 0xdb, 0xdb, 0xdd, 0xdd, 0xdf, 0xdf, 0xf1, 0xf1, 0xf1,
        0xf1, 0xf1, 0xf1, 0xf1, 0xf1, 0xf1, 0xf3, 0xf3, 0xf3, 0xf3, 0xf3, 0xf5, 0xf5, 0xf5, 0xf5, 0xf5,
        0xf5, 0xf5, 0xf7, 0xf7, 0xf7, 0xf7, 0xf9, 0xf9, 0xf9, 0xf9, 0xf9, 0xfb, 0xfb, 0xfd, 0xfd, 0xff,
    };

static inline __mmask64 ggx_load_mask64(const void* p) { uint64_t v; std::memcpy(&v, p, 8); return (__mmask64)v; }

static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}


// ---- rows: the PR's per-superblock bodies, per-64 activation fold ----
// Row addressing: superblock s at row + s * sbb (ggml layout), QAct 64-blocks at qn + 256*s + 64*qk,
// d64[qk] = the QAct fp32 scale of qn + 256*s + 64*qk. dw = the superblock's fp16 scale (x[i].d upstream).

float row_iq2_xxs_vnni(const uint8_t* row, int nsb, const int8_t* qn, const float* d64) {
    const __m512i compact = _mm512_loadu_si512((const void*)k_compact);
    const __m512i ptab = _mm512_loadu_si512((const void*)ggml_iq512_parity6);
    const __m512i scc0 = _mm512_loadu_si512((const void*)ggml_iq512_sc_qw[0]);
    const __m512i scc1 = _mm512_loadu_si512((const void*)ggml_iq512_sc_qw[1]);
    const __m512i scc2 = _mm512_loadu_si512((const void*)ggml_iq512_sc_qw[2]);
    const __m512i scc3 = _mm512_loadu_si512((const void*)ggml_iq512_sc_qw[3]);
    const __m512i sfield = _mm512_set1_epi64(0x352e2720352e2720LL);  // bit offsets 32, 39, 46, 53 (twice)
    const __m512i m1e = _mm512_set1_epi64(0x1e);
    const __m512i m01 = _mm512_set1_epi64(0x01);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i scc[4] = {scc0, scc1, scc2, scc3};
    __mmask64 sgn[4];
    __m256 accf = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = row + (size_t)s * 66;
        const float dw = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb));
        const __m512i q2 = _mm512_loadu_si512((const void*)(sb + 2));
        const __m512i g0 = ggml_iq512_grid_iq2_xxs(sb + 2 + 0);
        const __m512i g1 = ggml_iq512_grid_iq2_xxs(sb + 2 + 16);
        const __m512i g2 = ggml_iq512_grid_iq2_xxs(sb + 2 + 32);
        const __m512i g3 = ggml_iq512_grid_iq2_xxs(sb + 2 + 48);
        const __m512i sreg = ggml_iq512_even_signs(_mm512_permutexvar_epi8(compact, _mm512_multishift_epi64_epi8(sfield, q2)), ptab);
        _mm256_storeu_si256((__m256i*)sgn, _mm512_castsi512_si256(sreg));
        const __m512i sc = _mm512_ternarylogic_epi64(_mm512_srli_epi64(q2, 59), m1e, m01, 0xea);
        for (int qk = 0; qk < 4; ++qk) {
            __m512i q8 = _mm512_loadu_si512((const void*)(qn + (size_t)s * 256 + 64 * qk));
            q8 = _mm512_mask_sub_epi8(q8, ggx_load_mask64(&sgn[qk]), zero, q8);
            const __m512i g = qk == 0 ? g0 : qk == 1 ? g1 : qk == 2 ? g2 : g3;
            const __m512i sumi = _mm512_dpwssd_epi32(zero, _mm512_maddubs_epi16(g, q8), _mm512_permutexvar_epi16(scc[qk], sc));
            accf = _mm256_fmadd_ps(_mm256_set1_ps(dw * d64[4 * s + qk]), _mm256_cvtepi32_ps(ggml_iq512_fold(sumi)), accf);
        }
    }
    return 0.125f * hsum_float_8(accf);
}

float row_iq2_xs_vnni(const uint8_t* row, int nsb, const int8_t* qn, const float* d64) {
    static const uint8_t k_hi[64] = {  // high byte of every word -> 32 contiguous bytes
         1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53,55,57,59,61,63,
         1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53,55,57,59,61,63,
    };
    const __m512i hib = _mm512_loadu_si512((const void*)k_hi);
    const __m512i ptab = _mm512_loadu_si512((const void*)ggml_iq512_parity6);
    const __m512i scc0 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[0]);
    const __m512i scc1 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[1]);
    const __m512i scc2 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[2]);
    const __m512i scc3 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[3]);
    const __mmask64 kw = 0x5555555555555555ULL;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i scc[4] = {scc0, scc1, scc2, scc3};
    __mmask64 sgn[4];
    __m256 accf = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = row + (size_t)s * 74;
        const float dw = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb));
        const __m512i q2 = _mm512_loadu_si512((const void*)(sb + 2));
        const __m512i g0 = ggml_iq512_grid_iq2_xs((const uint16_t*)(sb + 2 + 0));
        const __m512i g1 = ggml_iq512_grid_iq2_xs((const uint16_t*)(sb + 2 + 16));
        const __m512i g2 = ggml_iq512_grid_iq2_xs((const uint16_t*)(sb + 2 + 32));
        const __m512i g3 = ggml_iq512_grid_iq2_xs((const uint16_t*)(sb + 2 + 48));
        const __m512i sreg = ggml_iq512_even_signs(_mm512_srli_epi16(_mm512_permutexvar_epi8(hib, q2), 1), ptab);
        _mm256_storeu_si256((__m256i*)sgn, _mm512_castsi512_si256(sreg));
        for (int qk = 0; qk < 4; ++qk) {
            __m512i q8 = _mm512_loadu_si512((const void*)(qn + (size_t)s * 256 + 64 * qk));
            q8 = _mm512_mask_sub_epi8(q8, ggx_load_mask64(&sgn[qk]), zero, q8);
            const __m512i g = qk == 0 ? g0 : qk == 1 ? g1 : qk == 2 ? g2 : g3;
            const __m512i sumi = _mm512_dpwssd_epi32(zero, _mm512_maddubs_epi16(g, q8), _mm512_maskz_permutexvar_epi8(kw, scc[qk], ggml_iq512_scales_16(sb + 66)));
            accf = _mm256_fmadd_ps(_mm256_set1_ps(dw * d64[4 * s + qk]), _mm256_cvtepi32_ps(ggml_iq512_fold(sumi)), accf);
        }
    }
    return 0.125f * hsum_float_8(accf);
}

float row_iq2_s_vnni(const uint8_t* row, int nsb, const int8_t* qn, const float* d64) {
    const __m512i scc0 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[0]);
    const __m512i scc1 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[1]);
    const __m512i scc2 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[2]);
    const __m512i scc3 = _mm512_loadu_si512((const void*)ggml_iq512_sc_16[3]);
    const __mmask64 kw = 0x5555555555555555ULL;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i scc[4] = {scc0, scc1, scc2, scc3};
    __m256 accf = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = row + (size_t)s * 82;
        const float dw = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb));
        const uint8_t* qs = sb + 2;
        const uint8_t* signs = sb + 34;  // one byte (8 sign bits) per 8 weights
        const __m512i g0 = ggml_iq512_grid_iq2_s(qs + 0, sb + 66 + 0);
        const __m512i g1 = ggml_iq512_grid_iq2_s(qs + 8, sb + 66 + 2);
        const __m512i g2 = ggml_iq512_grid_iq2_s(qs + 16, sb + 66 + 4);
        const __m512i g3 = ggml_iq512_grid_iq2_s(qs + 24, sb + 66 + 6);
        uint64_t s64[4];
        std::memcpy(s64, signs, 32);
        for (int qk = 0; qk < 4; ++qk) {
            __m512i q8 = _mm512_loadu_si512((const void*)(qn + (size_t)s * 256 + 64 * qk));
            q8 = _mm512_mask_sub_epi8(q8, _cvtu64_mask64(s64[qk]), zero, q8);
            const __m512i g = qk == 0 ? g0 : qk == 1 ? g1 : qk == 2 ? g2 : g3;
            const __m512i sumi = _mm512_dpwssd_epi32(zero, _mm512_maddubs_epi16(g, q8), _mm512_maskz_permutexvar_epi8(kw, scc[qk], ggml_iq512_scales_16(sb + 74)));
            accf = _mm256_fmadd_ps(_mm256_set1_ps(dw * d64[4 * s + qk]), _mm256_cvtepi32_ps(ggml_iq512_fold(sumi)), accf);
        }
    }
    return 0.125f * hsum_float_8(accf);
}

float row_iq3_xxs_vnni(const uint8_t* row, int nsb, const int8_t* qn, const float* d64) {
    const __m512i tl0 = _mm512_loadu_si512((const void*)(k_code_lo + 0));
    const __m512i tl1 = _mm512_loadu_si512((const void*)(k_code_lo + 64));
    const __m512i tl2 = _mm512_loadu_si512((const void*)(k_code_lo + 128));
    const __m512i tl3 = _mm512_loadu_si512((const void*)(k_code_lo + 192));
    const __m512i th0 = _mm512_loadu_si512((const void*)(k_code_hi + 0));
    const __m512i th1 = _mm512_loadu_si512((const void*)(k_code_hi + 64));
    const __m512i th2 = _mm512_loadu_si512((const void*)(k_code_hi + 128));
    const __m512i th3 = _mm512_loadu_si512((const void*)(k_code_hi + 192));
    const __m512i lv = _mm512_loadu_si512((const void*)k_level);
    const __m512i pl0 = _mm512_loadu_si512((const void*)k_place[0]);
    const __m512i pl1 = _mm512_loadu_si512((const void*)k_place[1]);
    const __m512i ptab = _mm512_loadu_si512((const void*)ggml_iq512_parity6);
    const __m512i sfield = _mm512_set1_epi64(0x352e2720150e0700LL);  // bit offsets 0, 7, 14, 21 of both dwords
    const __m512i m1e = _mm512_set1_epi32(0x1e);
    const __m512i m01 = _mm512_set1_epi32(0x01);
    const __mmask64 kodd = 0xaaaaaaaaaaaaaaaaULL;
    const __m512i zero = _mm512_setzero_si512();
    union { __m512i v; __mmask64 k[4]; int32_t sc[8]; } aux_m[2];
    __m256 accf = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = row + (size_t)s * 98;
        const float dw = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb));
        const __m512i q3 = _mm512_loadu_si512((const void*)(sb + 2));  // 64 grid indices
        const __mmask64 khi = _mm512_movepi8_mask(q3);
        const __m512i clo = _mm512_mask_blend_epi8(khi, _mm512_permutex2var_epi8(tl0, q3, tl1), _mm512_permutex2var_epi8(tl2, q3, tl3));
        const __m512i chi = _mm512_mask_blend_epi8(khi, _mm512_permutex2var_epi8(th0, q3, th1), _mm512_permutex2var_epi8(th2, q3, th3));
        const __m512i ca = _mm512_shuffle_i64x2(clo, chi, 0x44);  // entries  0..31: [lo | hi]
        const __m512i cb = _mm512_shuffle_i64x2(clo, chi, 0xee);  // entries 32..63: [lo | hi]
        __m512i p0 = _mm512_permutexvar_epi8(pl0, ca);
        __m512i p1 = _mm512_permutexvar_epi8(pl1, ca);
        __m512i p2 = _mm512_permutexvar_epi8(pl0, cb);
        __m512i p3 = _mm512_permutexvar_epi8(pl1, cb);
        p0 = _mm512_mask_blend_epi8(kodd, p0, _mm512_srli_epi16(p0, 4));  // odd bytes take the high nibble
        p1 = _mm512_mask_blend_epi8(kodd, p1, _mm512_srli_epi16(p1, 4));
        p2 = _mm512_mask_blend_epi8(kodd, p2, _mm512_srli_epi16(p2, 4));
        p3 = _mm512_mask_blend_epi8(kodd, p3, _mm512_srli_epi16(p3, 4));
        const __m512i g0 = _mm512_permutexvar_epi8(p0, lv);
        const __m512i g1 = _mm512_permutexvar_epi8(p1, lv);
        const __m512i g2 = _mm512_permutexvar_epi8(p2, lv);
        const __m512i g3 = _mm512_permutexvar_epi8(p3, lv);
        // per sub-block: uint32 = 4 x 7 sign bits | scale << 28
        const __m512i aux = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(sb + 66)));
        const __m512i sc = _mm512_ternarylogic_epi32(_mm512_srli_epi32(aux, 27), m1e, m01, 0xea);  // 2*ls+1 per dword
        aux_m[0].v = ggml_iq512_even_signs(_mm512_multishift_epi64_epi8(sfield, aux), ptab);
        aux_m[1].v = _mm512_or_si512(sc, _mm512_slli_epi32(sc, 16));
        GGML_IQ512_KEEP_IN_MEMORY(aux_m);
        for (int qk = 0; qk < 4; ++qk) {
            __m512i q8 = _mm512_loadu_si512((const void*)(qn + (size_t)s * 256 + 64 * qk));
            q8 = _mm512_mask_sub_epi8(q8, aux_m[0].k[qk], zero, q8);
            const __m512i g = qk == 0 ? g0 : qk == 1 ? g1 : qk == 2 ? g2 : g3;
            const __m512i dot = _mm512_maddubs_epi16(g, q8);
            // lanes 0..7 of the register belong to sub-block 2z, lanes 8..15 to 2z+1
            __m512i sumi = _mm512_mask_dpwssd_epi32(zero, 0x00ff, dot, _mm512_set1_epi32(aux_m[1].sc[2 * qk]));
            sumi = _mm512_mask_dpwssd_epi32(sumi, 0xff00, dot, _mm512_set1_epi32(aux_m[1].sc[2 * qk + 1]));
            accf = _mm256_fmadd_ps(_mm256_set1_ps(dw * d64[4 * s + qk]), _mm256_cvtepi32_ps(ggml_iq512_fold(sumi)), accf);
        }
    }
    return 0.25f * hsum_float_8(accf);
}

float row_iq3_s_vnni(const uint8_t* row, int nsb, const int8_t* qn, const float* d64) {
    const __m512i tl0 = _mm512_loadu_si512((const void*)(k_code_lo512 + 0));
    const __m512i tl1 = _mm512_loadu_si512((const void*)(k_code_lo512 + 64));
    const __m512i tl2 = _mm512_loadu_si512((const void*)(k_code_lo512 + 128));
    const __m512i tl3 = _mm512_loadu_si512((const void*)(k_code_lo512 + 192));
    const __m512i tl4 = _mm512_loadu_si512((const void*)(k_code_lo512 + 256));
    const __m512i tl5 = _mm512_loadu_si512((const void*)(k_code_lo512 + 320));
    const __m512i tl6 = _mm512_loadu_si512((const void*)(k_code_lo512 + 384));
    const __m512i tl7 = _mm512_loadu_si512((const void*)(k_code_lo512 + 448));
    const __m512i th0 = _mm512_loadu_si512((const void*)(k_code_hi512 + 0));
    const __m512i th1 = _mm512_loadu_si512((const void*)(k_code_hi512 + 64));
    const __m512i th2 = _mm512_loadu_si512((const void*)(k_code_hi512 + 128));
    const __m512i th3 = _mm512_loadu_si512((const void*)(k_code_hi512 + 192));
    const __m512i th4 = _mm512_loadu_si512((const void*)(k_code_hi512 + 256));
    const __m512i th5 = _mm512_loadu_si512((const void*)(k_code_hi512 + 320));
    const __m512i th6 = _mm512_loadu_si512((const void*)(k_code_hi512 + 384));
    const __m512i th7 = _mm512_loadu_si512((const void*)(k_code_hi512 + 448));
    const __m512i pl0 = _mm512_loadu_si512((const void*)k_place[0]);
    const __m512i pl1 = _mm512_loadu_si512((const void*)k_place[1]);
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ssh0 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4);
    const __m512i ssh1 = _mm512_setr_epi32(8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12);
    const __m512i ssh2 = _mm512_setr_epi32(16, 16, 16, 16, 16, 16, 16, 16, 20, 20, 20, 20, 20, 20, 20, 20);
    const __m512i ssh3 = _mm512_setr_epi32(24, 24, 24, 24, 24, 24, 24, 24, 28, 28, 28, 28, 28, 28, 28, 28);
    const __m512i sctab = _mm512_setr_epi32(0x00010001, 0x00030003, 0x00050005, 0x00070007, 0x00090009, 0x000b000b, 0x000d000d, 0x000f000f,
                                            0x00110011, 0x00130013, 0x00150015, 0x00170017, 0x00190019, 0x001b001b, 0x001d001d, 0x001f001f);
    const __m512i ssh[4] = {ssh0, ssh1, ssh2, ssh3};
    __m256 accf = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = row + (size_t)s * 110;
        const float dw = gguf_iq::fp16_bits_to_f32(gguf_iq::ld_u16_le(sb));
        uint64_t qh64;
        std::memcpy(&qh64, sb + 66, 8);
        const __mmask64 k8 = _cvtu64_mask64(qh64);                    // grid index bit 8
        const __m512i q3 = _mm512_loadu_si512((const void*)(sb + 2));  // grid index bits 0..7
        const __mmask64 k7 = _mm512_movepi8_mask(q3);
        const __m512i lo = _mm512_mask_blend_epi8(k8,
                _mm512_mask_blend_epi8(k7, _mm512_permutex2var_epi8(tl0, q3, tl1), _mm512_permutex2var_epi8(tl2, q3, tl3)),
                _mm512_mask_blend_epi8(k7, _mm512_permutex2var_epi8(tl4, q3, tl5), _mm512_permutex2var_epi8(tl6, q3, tl7)));
        const __m512i hi = _mm512_mask_blend_epi8(k8,
                _mm512_mask_blend_epi8(k7, _mm512_permutex2var_epi8(th0, q3, th1), _mm512_permutex2var_epi8(th2, q3, th3)),
                _mm512_mask_blend_epi8(k7, _mm512_permutex2var_epi8(th4, q3, th5), _mm512_permutex2var_epi8(th6, q3, th7)));
        const __m512i ca = _mm512_shuffle_i64x2(lo, hi, 0x44);  // entries  0..31: [lo | hi]
        const __m512i cb = _mm512_shuffle_i64x2(lo, hi, 0xee);  // entries 32..63: [lo | hi]
        const __m512i sa = _mm512_srli_epi16(ca, 4);
        const __m512i sbh = _mm512_srli_epi16(cb, 4);
        const __m512i g0 = _mm512_and_si512(_mm512_permutex2var_epi8(ca, pl0, sa), m0f);
        const __m512i g1 = _mm512_and_si512(_mm512_permutex2var_epi8(ca, pl1, sa), m0f);
        const __m512i g2 = _mm512_and_si512(_mm512_permutex2var_epi8(cb, pl0, sbh), m0f);
        const __m512i g3 = _mm512_and_si512(_mm512_permutex2var_epi8(cb, pl1, sbh), m0f);
        uint64_t s64[4];
        std::memcpy(s64, sb + 74, 32);  // one sign bit per weight
        uint32_t s32;
        std::memcpy(&s32, sb + 106, 4);
        const __m512i vs = _mm512_set1_epi32((int)s32);
        for (int qk = 0; qk < 4; ++qk) {
            __m512i q8 = _mm512_loadu_si512((const void*)(qn + (size_t)s * 256 + 64 * qk));
            q8 = _mm512_mask_sub_epi8(q8, _cvtu64_mask64(s64[qk]), zero, q8);
            const __m512i g = qk == 0 ? g0 : qk == 1 ? g1 : qk == 2 ? g2 : g3;
            const __m512i dot = _mm512_maddubs_epi16(g, q8);
            // register z: scale nibble 2z (lanes 0..7) and 2z+1 (lanes 8..15); sctab[ls] = (2*ls+1) | (2*ls+1) << 16
            const __m512i sumi = _mm512_dpwssd_epi32(zero, dot, _mm512_permutexvar_epi32(_mm512_srlv_epi32(vs, ssh[qk]), sctab));
            accf = _mm256_fmadd_ps(_mm256_set1_ps(dw * d64[4 * s + qk]), _mm256_cvtepi32_ps(ggml_iq512_fold(sumi)), accf);
        }
    }
    return hsum_float_8(accf);
}

}  // namespace

void rows_dot_q_gguf_avx512vnni(int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                                const QAct& q, float* out) {
    (void)rows;  // row geometry comes from base/r0/K; kept for RowsDotQFn shape
    (void)x;     // the dots consume the quantized activations, not float x
    const int nsb = K >> 8;
    switch (code) {
        case gguf_iq::CODE_IQ3_XXS:
            for (int i = 0; i < nrows; ++i)
                out[i] = row_iq3_xxs_vnni(base + (size_t)(r0 + i) * (size_t)nsb * 98, nsb, q.qn, q.d);
            return;
        case gguf_iq::CODE_IQ3_S:
            for (int i = 0; i < nrows; ++i)
                out[i] = row_iq3_s_vnni(base + (size_t)(r0 + i) * (size_t)nsb * 110, nsb, q.qn, q.d);
            return;
        case gguf_iq::CODE_IQ2_XXS:
            for (int i = 0; i < nrows; ++i)
                out[i] = row_iq2_xxs_vnni(base + (size_t)(r0 + i) * (size_t)nsb * 66, nsb, q.qn, q.d);
            return;
        case gguf_iq::CODE_IQ2_XS:
            for (int i = 0; i < nrows; ++i)
                out[i] = row_iq2_xs_vnni(base + (size_t)(r0 + i) * (size_t)nsb * 74, nsb, q.qn, q.d);
            return;
        case gguf_iq::CODE_IQ2_S:
            for (int i = 0; i < nrows; ++i)
                out[i] = row_iq2_s_vnni(base + (size_t)(r0 + i) * (size_t)nsb * 82, nsb, q.qn, q.d);
            return;
        default: return;
    }
}

}  // namespace nemochonk::cpux
