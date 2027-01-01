// ncx_gguf_iq.hpp - Host + HIP/CUDA decoders for all 10 GGUF quant types used by
// NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF (Q8_0, Q4_K, IQ2_XXS, IQ2_XS, IQ2_S,
// IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_XS).
// Uses the canonical IQ codebook tables and unpack helpers from quant/codecs/iq_grids.h.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <cstdint>
#include <cstring>

#include "../../../quant/codecs/iq_grids.h"

// Device-side deps of the EXPDEC q8_1 + dp4a path below; included at global scope (before the namespace).
#if !defined(NCX_GGUF_IQ_HOST_ONLY) && (defined(GGML_COMMON_IMPL_HIP) || defined(GGML_COMMON_IMPL_CUDA))
#include "strata/kernels/dp4a.hpp"
#include "strata/hip_compat/intrinsics.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#endif

// Note: Canonical IQ grids and unpack helpers are pulled from quant/codecs/iq_grids.h.
// If the TU defines NCX_GGUF_IQ_DEVICE_ONLY, only device helpers are emitted.
// If the TU defines NCX_GGUF_IQ_HOST_ONLY, only host helpers are emitted.

namespace nemochonk::gguf_iq {

enum : int {
    CODE_Q8_0    = 24,  // ggml 8,  272 B / 256 (8 x 34 B)
    CODE_Q4_K    = 25,  // ggml 12, 144 B / 256
    CODE_IQ2_XXS = 26,  // ggml 16,  66 B / 256
    CODE_IQ2_XS  = 27,  // ggml 17,  74 B / 256
    CODE_IQ3_XXS = 28,  // ggml 18,  98 B / 256
    CODE_IQ1_S   = 29,  // ggml 19,  50 B / 256
    CODE_IQ3_S   = 30,  // ggml 21, 110 B / 256
    CODE_IQ2_S   = 31,  // ggml 22,  82 B / 256
    CODE_IQ4_XS  = 32,  // ggml 23, 136 B / 256
    CODE_IQ1_M   = 33,  // ggml 29,  56 B / 256
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define NEMOCHONK_IQ_HD __host__ __device__ __forceinline__
#define NEMOCHONK_IQ_DEV __device__ __forceinline__
#else
#define NEMOCHONK_IQ_HD inline
#define NEMOCHONK_IQ_DEV inline
#endif

NEMOCHONK_IQ_HD bool is_gguf_iq_code(int code) {
    return code >= CODE_Q8_0 && code <= CODE_IQ1_M;
}

// gguf-expdec (24.12.): codes covered by the EXPDEC q8_1 + dp4a expert path (nemochonk_kernels.cu). Extend as
// more vec_dot forms are ported; pairs with other codes keep the naive lane-dot kernels.
NEMOCHONK_IQ_HD bool expdec_q8_code_ok(int code) {
    return code == CODE_IQ3_XXS || code == CODE_IQ3_S ||
           code == CODE_IQ2_XXS || code == CODE_IQ2_XS || code == CODE_IQ2_S;
}
// gguf-sdot4: the codes the grouped RDNA2 sdot4 K-major kernels decode (gguf_chunk_to_i8 below; same set), and
// the two codes whose 32-weight sections carry two scales (chunks 0,1 vs 2,3)
NEMOCHONK_IQ_HD bool sdot4_code_ok(int code) { return expdec_q8_code_ok(code); }
NEMOCHONK_IQ_HD bool gguf_dual_scale(int code) { return code == CODE_IQ2_XS || code == CODE_IQ2_S; }

// words of the codebook a code stages into shared (uint32 view of the u32/u64 tables)
NEMOCHONK_IQ_HD int expdec_q8_lut_words(int code) {
    switch (code) {
        case CODE_IQ3_XXS: return 256;   // iq3xxs_grid u32[256]
        case CODE_IQ3_S:   return 512;   // iq3s_grid    u32[512]
        case CODE_IQ2_XXS: return 512;   // iq2xxs_grid  u64[256]
        case CODE_IQ2_XS:  return 1024;  // iq2xs_grid   u64[512]
        case CODE_IQ2_S:   return 2048;  // iq2s_grid    u64[1024]
        default:           return 0;
    }
}

NEMOCHONK_IQ_HD int gguf_sb_bytes(int code) {
    switch (code) {
        case CODE_Q8_0:    return 272;
        case CODE_Q4_K:    return 144;
        case CODE_IQ2_XXS: return 66;
        case CODE_IQ2_XS:  return 74;
        case CODE_IQ3_XXS: return 98;
        case CODE_IQ1_S:   return 50;
        case CODE_IQ3_S:   return 110;
        case CODE_IQ2_S:   return 82;
        case CODE_IQ4_XS:  return 136;
        case CODE_IQ1_M:   return 56;
        default:           return 0;
    }
}

NEMOCHONK_IQ_HD int code_from_ggml_type(uint32_t gid) {
    switch (gid) {
        case 0:  return 17;            // F32 -> C_F32
        case 8:  return CODE_Q8_0;
        case 12: return CODE_Q4_K;
        case 16: return CODE_IQ2_XXS;
        case 17: return CODE_IQ2_XS;
        case 18: return CODE_IQ3_XXS;
        case 19: return CODE_IQ1_S;
        case 21: return CODE_IQ3_S;
        case 22: return CODE_IQ2_S;
        case 23: return CODE_IQ4_XS;
        case 29: return CODE_IQ1_M;
        case 30: return 16;            // BF16 -> C_BF16
        default: return 0;
    }
}

NEMOCHONK_IQ_HD const char* code_name(int code) {
    switch (code) {
        case CODE_Q8_0:    return "Q8_0";
        case CODE_Q4_K:    return "Q4_K";
        case CODE_IQ2_XXS: return "IQ2_XXS";
        case CODE_IQ2_XS:  return "IQ2_XS";
        case CODE_IQ3_XXS: return "IQ3_XXS";
        case CODE_IQ1_S:   return "IQ1_S";
        case CODE_IQ3_S:   return "IQ3_S";
        case CODE_IQ2_S:   return "IQ2_S";
        case CODE_IQ4_XS:  return "IQ4_XS";
        case CODE_IQ1_M:   return "IQ1_M";
        default:           return "?";
    }
}

using ::strata::quant::ld_u16_le;
using ::strata::quant::ld_u32_le;
using ::strata::quant::fp16_bits_to_f32;
using ::strata::quant::get_scale_min_k4_le;

#if !defined(NCX_GGUF_IQ_DEVICE_ONLY) && defined(GGML_COMMON_IMPL_CPP)
// ---- Host exact dequantizer for one 256-weight superblock (matches engine/src/quant/dequant.cpp bit-for-bit) ----
inline void dequant_sb_host(int code, const uint8_t* sb, float* y) {
    constexpr float kIq1sDelta = 0.125f;
    switch (code) {
        case CODE_Q8_0: {
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* b = sb + ib * 34;
                const float d = fp16_bits_to_f32(ld_u16_le(b));
                for (int j = 0; j < 32; ++j) y[ib * 32 + j] = d * (float)(int8_t)b[2 + j];
            }
            return;
        }
        case CODE_Q4_K: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const float dmin = fp16_bits_to_f32(ld_u16_le(sb + 2));
            const uint8_t* scales = sb + 4;
            const uint8_t* q = sb + 16;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4_le(is + 0, scales, &sc, &m);
                const float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4_le(is + 1, scales, &sc, &m);
                const float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (float)(q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (float)(q[l] >> 4)  - m2;
                q += 32;
                is += 2;
            }
            return;
        }
        case CODE_IQ2_XXS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t* qs = sb + 2;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux0 = ld_u32_le(qs + 8 * ib32 + 0);
                const uint32_t aux1 = ld_u32_le(qs + 8 * ib32 + 4);
                const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = ::strata::quant::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t signs = ::strata::quant::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = (float)((g64 >> (8 * j)) & 0xFFu);
                        y[ib32 * 32 + l * 8 + j] = db * gv * ((signs & ::strata::quant::kmask_iq2xs[j]) ? -1.f : 1.f);
                    }
                }
            }
            return;
        }
        case CODE_IQ2_XS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t* qs = sb + 2;
            const uint8_t* scales = sb + 66;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + (float)(scales[ib32] & 0xFu)) * 0.25f;
                const float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t qv = ld_u16_le(qs + 2 * (4 * ib32 + l));
                    const uint64_t g64 = ::strata::quant::iq2xs_grid[qv & 511u];
                    const uint8_t signs = ::strata::quant::ksigns_iq2xs[qv >> 9];
                    const float db = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        const float gv = (float)((g64 >> (8 * j)) & 0xFFu);
                        y[ib32 * 32 + l * 8 + j] = db * gv * ((signs & ::strata::quant::kmask_iq2xs[j]) ? -1.f : 1.f);
                    }
                }
            }
            return;
        }
        case CODE_IQ2_S: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t* qs = sb + 2;
            const uint8_t* signs_base = sb + 34;
            const uint8_t* qh = sb + 66;
            const uint8_t* scales = sb + 74;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + (float)(scales[ib32] & 0xFu)) * 0.25f;
                const float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const int idx = (int)qs[ib32 * 4 + l] | (((int)qh[ib32] << (8 - 2 * l)) & 0x300);
                    const uint64_t g64 = ::strata::quant::iq2s_grid[idx];
                    const uint8_t sg = signs_base[ib32 * 4 + l];
                    const float db = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        const float gv = (float)((g64 >> (8 * j)) & 0xFFu);
                        y[ib32 * 32 + l * 8 + j] = db * gv * ((sg & ::strata::quant::kmask_iq2xs[j]) ? -1.f : 1.f);
                    }
                }
            }
            return;
        }
        case CODE_IQ3_XXS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t* qs = sb + 2;
            const uint8_t* sas = sb + 66;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux = ld_u32_le(sas + 4 * ib32);
                const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = ::strata::quant::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    const uint32_t g1 = ::strata::quant::iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
                    const uint32_t g2 = ::strata::quant::iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        y[ib32 * 32 + l * 8 + j + 0] = db * (float)((g1 >> (8 * j)) & 0xFFu) * ((sg & ::strata::quant::kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                        y[ib32 * 32 + l * 8 + j + 4] = db * (float)((g2 >> (8 * j)) & 0xFFu) * ((sg & ::strata::quant::kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                    }
                }
            }
            return;
        }
        case CODE_IQ3_S: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t* qs = sb + 2;
            const uint8_t* qh = sb + 66;
            const uint8_t* signs_base = sb + 74;
            const uint8_t* scales = sb + 106;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t scb = scales[ib32 >> 1];
                const float db = d * (float)(1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xFu)));
                const uint8_t qhb = qh[ib32];
                for (int l = 0; l < 4; ++l) {
                    const int i1 = (int)qs[ib32 * 8 + 2 * l + 0] | (((int)qhb << (8 - 2 * l)) & 0x100);
                    const int i2 = (int)qs[ib32 * 8 + 2 * l + 1] | (((int)qhb << (7 - 2 * l)) & 0x100);
                    const uint32_t g1 = ::strata::quant::iq3s_grid[i1];
                    const uint32_t g2 = ::strata::quant::iq3s_grid[i2];
                    const uint8_t sg = signs_base[ib32 * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        y[ib32 * 32 + l * 8 + j + 0] = db * (float)((g1 >> (8 * j)) & 0xFFu) * ((sg & ::strata::quant::kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                        y[ib32 * 32 + l * 8 + j + 4] = db * (float)((g2 >> (8 * j)) & 0xFFu) * ((sg & ::strata::quant::kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                    }
                }
            }
            return;
        }
        case CODE_IQ1_S: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t* qs = sb + 2;
            const uint8_t* qh = sb + 34;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhv = ld_u16_le(qh + 2 * ib);
                const float dl = d * (float)(2 * ((qhv >> 12) & 7) + 1);
                const float delta = (qhv & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
                for (int l = 0; l < 4; ++l) {
                    const int idx = (int)qs[ib * 4 + l] | (((int)(qhv >> (3 * l)) & 7) << 8);
                    const uint64_t g64 = ::strata::quant::iq1s_grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = (int8_t)((g64 >> (8 * j)) & 0xFFu);
                        y[ib * 32 + l * 8 + j] = dl * ((float)gv + delta);
                    }
                }
            }
            return;
        }
        case CODE_IQ1_M: {
            const uint8_t* qs = sb + 0;
            const uint8_t* qh = sb + 32;
            const uint8_t* scales_b = sb + 48;
            const uint16_t s0 = ld_u16_le(scales_b + 0);
            const uint16_t s1 = ld_u16_le(scales_b + 2);
            const uint16_t s2 = ld_u16_le(scales_b + 4);
            const uint16_t s3 = ld_u16_le(scales_b + 6);
            const uint16_t sc[4] = {s0, s1, s2, s3};
            const uint16_t dh = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = fp16_bits_to_f32(dh);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sci = sc[ib >> 1];
                const int sh = 6 * (ib & 1);
                const float dl1 = d * (float)(2 * ((sci >> (sh + 0)) & 7) + 1);
                const float dl2 = d * (float)(2 * ((sci >> (sh + 3)) & 7) + 1);
                const uint8_t qh0 = qh[ib * 2 + 0], qh1 = qh[ib * 2 + 1];
                const int idx[4] = {
                    (int)qs[ib * 4 + 0] | (((int)qh0 << 8) & 0x700),
                    (int)qs[ib * 4 + 1] | (((int)qh0 << 4) & 0x700),
                    (int)qs[ib * 4 + 2] | (((int)qh1 << 8) & 0x700),
                    (int)qs[ib * 4 + 3] | (((int)qh1 << 4) & 0x700),
                };
                const float delta[4] = {
                    (qh0 & 0x08u) ? -kIq1sDelta : kIq1sDelta,
                    (qh0 & 0x80u) ? -kIq1sDelta : kIq1sDelta,
                    (qh1 & 0x08u) ? -kIq1sDelta : kIq1sDelta,
                    (qh1 & 0x80u) ? -kIq1sDelta : kIq1sDelta,
                };
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = ::strata::quant::iq1s_grid[idx[l]];
                    const float dl = (l < 2) ? dl1 : dl2;
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = (int8_t)((g64 >> (8 * j)) & 0xFFu);
                        y[ib * 32 + l * 8 + j] = dl * ((float)gv + delta[l]);
                    }
                }
            }
            return;
        }
        case CODE_IQ4_XS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint16_t scales_h = ld_u16_le(sb + 2);
            const uint8_t* scales_l = sb + 4;
            const uint8_t* qs = sb + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[ib * 32 + j +  0] = dl * (float)::strata::quant::kvalues_iq4nl[qs[ib * 16 + j] & 0xF];
                    y[ib * 32 + j + 16] = dl * (float)::strata::quant::kvalues_iq4nl[qs[ib * 16 + j] >> 4];
                }
            }
            return;
        }
        default:
            for (int i = 0; i < 256; ++i) y[i] = 0.0f;
            return;
    }
}

inline void dequant_row_host(int code, const uint8_t* row, float* dst, int K) {
    const int sbb = gguf_sb_bytes(code);
    const int nsb = K >> 8;
    for (int s = 0; s < nsb; ++s) dequant_sb_host(code, row + (size_t)s * sbb, dst + (size_t)s * 256);
}

inline float dot_row_host(int code, const uint8_t* row, const float* x, int K) {
    float buf[256];
    const int sbb = gguf_sb_bytes(code);
    const int nsb = K >> 8;
    float acc = 0.0f;
    for (int s = 0; s < nsb; ++s) {
        dequant_sb_host(code, row + (size_t)s * sbb, buf);
        const float* xs = x + (size_t)s * 256;
        for (int i = 0; i < 256; ++i) acc += buf[i] * xs[i];
    }
    return acc;
}
#endif  // host exact

#if !defined(NCX_GGUF_IQ_HOST_ONLY) && (defined(GGML_COMMON_IMPL_HIP) || defined(GGML_COMMON_IMPL_CUDA))
// ---- Device Wave32 lane-cooperative dot of 256-weight GGUF superblock ----
// Lane l (0..31) owns 8 contiguous weights (8*l .. 8*l+7) of the 256-weight superblock!
// For Q4_K and IQ4_XS, weights inside each 64/32 sub-block are interleaved lo/hi nibbles,
// so lane l maps directly to the exact sub-block/index without LDS or warp divergence.
NEMOCHONK_IQ_DEV float lane_dot_gguf_sb(int code, const uint8_t* sb, const float* xs, int lane) {
    constexpr float kIq1sDelta = 0.125f;
    const int ib32 = lane >> 2;  // 0..7 (32 weights each)
    const int l4   = lane & 3;   // 0..3 (8 weights each within the 32-weight group)
    const float* xl = xs + lane * 8;
    float sum = 0.0f;

    switch (code) {
        case CODE_Q8_0: {
            const uint8_t* b = sb + ib32 * 34;
            const float d = fp16_bits_to_f32(ld_u16_le(b));
            const int8_t* q = reinterpret_cast<const int8_t*>(b + 2 + l4 * 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf((float)q[j], xl[j], sum);
            return sum * d;
        }
        case CODE_Q4_K: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const float dmin = fp16_bits_to_f32(ld_u16_le(sb + 2));
            const int grp64 = ib32 >> 1;   // 0..3
            const int half  = ib32 & 1;    // 0 = low nibbles, 1 = high nibbles
            uint8_t sc, m;
            get_scale_min_k4_le(grp64 * 2 + half, sb + 4, &sc, &m);
            const float dl = d * (float)sc;
            const float ml = dmin * (float)m;
            const uint8_t* q = sb + 16 + grp64 * 32 + l4 * 8;
            float s_x = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t nib = half ? (q[j] >> 4) : (q[j] & 0xFu);
                sum = fmaf((float)nib, xl[j], sum);
                s_x += xl[j];
            }
            return dl * sum - ml * s_x;
        }
        case CODE_IQ2_XXS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t* qs = sb + 2 + ib32 * 8;
            const uint32_t aux0 = ld_u32_le(qs + 0);
            const uint32_t aux1 = ld_u32_le(qs + 4);
            const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            const uint64_t g64 = ::strata::quant::iq2xxs_grid[(aux0 >> (8 * l4)) & 0xFFu];
            const uint8_t sg = ::strata::quant::ksigns_iq2xs[(aux1 >> (7 * l4)) & 127u];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((g64 >> (8 * j)) & 0xFFu);
                const float w = (sg & (1u << j)) ? -gv : gv;
                sum = fmaf(w, xl[j], sum);
            }
            return db * sum;
        }
        case CODE_IQ2_XS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t scb = sb[66 + ib32];
            const float db = d * (0.5f + (float)((l4 < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
            const uint16_t qv = ld_u16_le(sb + 2 + 2 * lane);
            const uint64_t g64 = ::strata::quant::iq2xs_grid[qv & 511u];
            const uint8_t sg = ::strata::quant::ksigns_iq2xs[qv >> 9];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((g64 >> (8 * j)) & 0xFFu);
                const float w = (sg & (1u << j)) ? -gv : gv;
                sum = fmaf(w, xl[j], sum);
            }
            return db * sum;
        }
        case CODE_IQ2_S: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t scb = sb[74 + ib32];
            const float db = d * (0.5f + (float)((l4 < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
            const int idx = (int)sb[2 + lane] | (((int)sb[66 + ib32] << (8 - 2 * l4)) & 0x300);
            const uint64_t g64 = ::strata::quant::iq2s_grid[idx];
            const uint8_t sg = sb[34 + lane];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((g64 >> (8 * j)) & 0xFFu);
                const float w = (sg & (1u << j)) ? -gv : gv;
                sum = fmaf(w, xl[j], sum);
            }
            return db * sum;
        }
        case CODE_IQ3_XXS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint32_t aux = ld_u32_le(sb + 66 + 4 * ib32);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint8_t sg = ::strata::quant::ksigns_iq2xs[(aux >> (7 * l4)) & 127u];
            const uint32_t g1 = ::strata::quant::iq3xxs_grid[sb[2 + 2 * lane + 0]];
            const uint32_t g2 = ::strata::quant::iq3xxs_grid[sb[2 + 2 * lane + 1]];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = (float)((g1 >> (8 * j)) & 0xFFu);
                const float v2 = (float)((g2 >> (8 * j)) & 0xFFu);
                sum = fmaf((sg & (1u << (j + 0))) ? -v1 : v1, xl[j + 0], sum);
                sum = fmaf((sg & (1u << (j + 4))) ? -v2 : v2, xl[j + 4], sum);
            }
            return db * sum;
        }
        case CODE_IQ3_S: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint8_t scb = sb[106 + (ib32 >> 1)];
            const float db = d * (float)(1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xFu)));
            const uint8_t qhb = sb[66 + ib32];
            const int i1 = (int)sb[2 + 2 * lane + 0] | (((int)qhb << (8 - 2 * l4)) & 0x100);
            const int i2 = (int)sb[2 + 2 * lane + 1] | (((int)qhb << (7 - 2 * l4)) & 0x100);
            const uint32_t g1 = ::strata::quant::iq3s_grid[i1];
            const uint32_t g2 = ::strata::quant::iq3s_grid[i2];
            const uint8_t sg = sb[74 + lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = (float)((g1 >> (8 * j)) & 0xFFu);
                const float v2 = (float)((g2 >> (8 * j)) & 0xFFu);
                sum = fmaf((sg & (1u << (j + 0))) ? -v1 : v1, xl[j + 0], sum);
                sum = fmaf((sg & (1u << (j + 4))) ? -v2 : v2, xl[j + 4], sum);
            }
            return db * sum;
        }
        case CODE_IQ1_S: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint16_t qhv = ld_u16_le(sb + 34 + 2 * ib32);
            const float dl = d * (float)(2 * ((qhv >> 12) & 7) + 1);
            const float delta = (qhv & 0x8000u) ? -kIq1sDelta : kIq1sDelta;
            const int idx = (int)sb[2 + lane] | (((int)(qhv >> (3 * l4)) & 7) << 8);
            const uint32_t g32 = ::strata::quant::iq1s_grid_gpu[idx];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int gv0 = (int)((g32 >> (8 * k)) & 0xFu) - 1;
                const int gv1 = (int)((g32 >> (8 * k + 4)) & 0xFu) - 1;
                sum = fmaf((float)gv0 + delta, xl[k], sum);
                sum = fmaf((float)gv1 + delta, xl[k + 4], sum);
            }
            return dl * sum;
        }
        case CODE_IQ1_M: {
            const uint16_t s0 = ld_u16_le(sb + 48);
            const uint16_t s1 = ld_u16_le(sb + 50);
            const uint16_t s2 = ld_u16_le(sb + 52);
            const uint16_t s3 = ld_u16_le(sb + 54);
            const uint16_t dh = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = fp16_bits_to_f32(dh);
            const uint16_t sci = ld_u16_le(sb + 48 + 2 * (ib32 >> 1));
            const int sh = 6 * (ib32 & 1) + ((l4 >= 2) ? 3 : 0);
            const float dl = d * (float)(2 * ((sci >> sh) & 7) + 1);
            const uint8_t qhb = sb[32 + ib32 * 2 + (l4 >> 1)];
            const int hi_sh = (l4 & 1) ? 4 : 8;
            const int idx = (int)sb[lane] | (((int)qhb << hi_sh) & 0x700);
            const float delta = (qhb & ((l4 & 1) ? 0x80u : 0x08u)) ? -kIq1sDelta : kIq1sDelta;
            const uint32_t g32 = ::strata::quant::iq1s_grid_gpu[idx];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int gv0 = (int)((g32 >> (8 * k)) & 0xFu) - 1;
                const int gv1 = (int)((g32 >> (8 * k + 4)) & 0xFu) - 1;
                sum = fmaf((float)gv0 + delta, xl[k], sum);
                sum = fmaf((float)gv1 + delta, xl[k + 4], sum);
            }
            return dl * sum;
        }
        case CODE_IQ4_XS: {
            const float d = fp16_bits_to_f32(ld_u16_le(sb + 0));
            const uint16_t scales_h = ld_u16_le(sb + 2);
            const int ls = ((sb[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xF) | (((scales_h >> (2 * ib32)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            const int hi = (l4 >= 2) ? 1 : 0;
            const uint8_t* q = sb + 8 + ib32 * 16 + (l4 & 1) * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int nib = hi ? (q[j] >> 4) : (q[j] & 0xFu);
                sum = fmaf((float)::strata::quant::kvalues_iq4nl[nib], xl[j], sum);
            }
            return dl * sum;
        }
        default:
            return 0.0f;
    }
}

// ---------------------------------------------------------------- EXPDEC q8_1 + dp4a device dots (gguf-expdec)
// The Qwen4 EXPDEC decode design on the GGUF IQ layout: activations quantized to q8_1 (the fork's adopted
// strata::kernels quantizer: q8_1_finite / q8_1_quant / q8_1_ds) and every 32-weight IQ3_XXS section dotted
// with 8 STRATA_DP4A (v_dot4_i32_i8 on gfx1030) instead of 32 fp32 FMAs. Byte offsets, codebook and sign
// handling are exactly the host dequantizer's above; the per-section integer scale trick and the zero-carry
// positive-grid sign identity are iq_kernels.cu's proven Split<18> forms. Decoded weights are unchanged -
// only the summation differs (int8 activations, integer per-section scaling), which the numerics self-check
// reports. X layout (one row of K values): K/4 packed int32 words (block g = words 8g..8g+7, 4 int8 lanes
// each) + K/32 half2 block scales (xd[g]).

// Unaligned-safe coalesced little-endian loads for device IQ superblock headers/payloads
// (superblock strides are 2-byte aligned; __builtin_memcpy lowers to global_load_dword/dwordx2 on gfx1030).
#if defined(__HIP_DEVICE_COMPILE__)
#define NCX_IQ_GPTR const uint8_t __attribute__((address_space(1)))*
#else
#define NCX_IQ_GPTR const uint8_t*
#endif
NEMOCHONK_IQ_DEV uint16_t ld_u16_fast(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, (NCX_IQ_GPTR)p, sizeof(v));
    return v;
}
NEMOCHONK_IQ_DEV uint32_t ld_u32_fast(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, (NCX_IQ_GPTR)p, sizeof(v));
    return v;
}
NEMOCHONK_IQ_DEV uint64_t ld_u64_fast(const uint8_t* p) {
    uint64_t v;
    __builtin_memcpy(&v, (NCX_IQ_GPTR)p, sizeof(v));
    return v;
}

// Dot of one 32-weight IQ3_XXS section (sb = superblock base, wsb = section 0..7 inside it) against one
// q8_1 block. `grid` is the caller-staged codebook (shared) or the global iq3xxs_grid.
// Hoists qs8 + aux32 + dw loads out of l=0..3 so all global reads batch before the dot loop.
NEMOCHONK_IQ_DEV float dot_iq3xxs_sb_q8(const uint8_t* sb, int wsb, const int* x8w, half2 ds, const uint32_t* grid) {
    const uint16_t dw_bits = ld_u16_fast(sb);
    const uint64_t qs8 = ld_u64_fast(sb + 2 + 8 * wsb);
    const uint32_t aux32 = ld_u32_fast(sb + 66 + 4 * wsb);
    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
        const uint32_t v = (aux32 >> (7 * l)) & 0x7Fu;
        const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);   // = ksigns_iq2xs[v]
        const int gl = strata::hip_compat::apply_signs_nib_pos(grid[qpair & 0xFFu], sg);
        const int gh = strata::hip_compat::apply_signs_nib_pos(grid[qpair >> 8], sg >> 4);
        sumi = STRATA_DP4A(gl, x8w[2 * l + 0], sumi);
        sumi = STRATA_DP4A(gh, x8w[2 * l + 1], sumi);
    }
    const int ls = (int)(aux32 >> 28);
    sumi = (__mul24(ls, sumi) + sumi / 2) / 2;   // d * (0.5 + ls) * 0.5 in exact integers (iq_kernels.cu Split<18>)
    const half dw = __ushort_as_half((unsigned short)dw_bits);
    return strata_scale_mul_f16(dw, ds) * (float)sumi;
}

// IQ3_S: qs 2-byte grid pairs (+ qh bit 8), full sign byte per group, ls = 1 + 2 * scale nibble.
NEMOCHONK_IQ_DEV float dot_iq3s_sb_q8(const uint8_t* sb, int wsb, const int* x8w, half2 ds, const uint32_t* lut) {
    const uint16_t dw_bits = ld_u16_fast(sb);
    const uint64_t qs8 = ld_u64_fast(sb + 2 + 8 * wsb);
    const uint32_t sg4 = ld_u32_fast(sb + 74 + 4 * wsb);
    const uint8_t qhb = sb[66 + wsb];
    const uint8_t scb = sb[106 + (wsb >> 1)];
    const int ls = 1 + 2 * ((wsb & 1) ? (scb >> 4) : (scb & 0xFu));
    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
        const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
        const int gl = strata::hip_compat::apply_signs_nib_pos(lut[(qpair & 0xFFu) | (uint32_t)((qhb << (8 - 2 * l)) & 0x100)], sg);
        const int gh = strata::hip_compat::apply_signs_nib_pos(lut[(qpair >> 8) | (uint32_t)((qhb << (7 - 2 * l)) & 0x100)], sg >> 4);
        sumi = STRATA_DP4A(gl, x8w[2 * l + 0], sumi);
        sumi = STRATA_DP4A(gh, x8w[2 * l + 1], sumi);
    }
    sumi = __mul24(sumi, ls);
    const half dw = __ushort_as_half((unsigned short)dw_bits);
    return strata_scale_mul_f16(dw, ds) * (float)sumi;
}

// IQ2_XXS: aux0 = 4 grid-index bytes, aux1 = 4 x 7-bit sign fields + 4-bit scale; ls trick (aux>>27)|1.
NEMOCHONK_IQ_DEV float dot_iq2xxs_sb_q8(const uint8_t* sb, int wsb, const int* x8w, half2 ds, const uint32_t* lut) {
    const uint16_t dw_bits = ld_u16_fast(sb);
    const uint64_t aux64 = ld_u64_fast(sb + 2 + 8 * wsb);
    const uint32_t aux0 = (uint32_t)aux64;
    const uint32_t aux1 = (uint32_t)(aux64 >> 32);
    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
        const uint2 grid_pos = reinterpret_cast<const uint2*>(lut)[idx];
        const uint32_t v = (aux1 >> (7 * l)) & 0x7Fu;
        const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
        const int gl = strata::hip_compat::apply_signs_nib_pos(grid_pos.x, sg);
        const int gh = strata::hip_compat::apply_signs_nib_pos(grid_pos.y, sg >> 4);
        sumi = STRATA_DP4A(gl, x8w[2 * l + 0], sumi);
        sumi = STRATA_DP4A(gh, x8w[2 * l + 1], sumi);
    }
    const int ls = (int)((aux1 >> 27) | 1);   // int first: sumi is signed (iq_kernels.cu Split<16> form)
    sumi = __mul24(sumi, ls) / 8;
    const half dw = __ushort_as_half((unsigned short)dw_bits);
    return strata_scale_mul_f16(dw, ds) * (float)sumi;
}

// IQ2_XS: 2-byte qv per group (9-bit grid index + 7-bit sign field), per-section scale byte (lo = groups
// 0..1, hi = groups 2..3), the (sumi0*ls0 + sumi1*ls1 + (sumi0+sumi1)/2)/4 scale form.
NEMOCHONK_IQ_DEV float dot_iq2xs_sb_q8(const uint8_t* sb, int wsb, const int* x8w, half2 ds, const uint32_t* lut) {
    const uint16_t dw_bits = ld_u16_fast(sb);
    const uint64_t qs8 = ld_u64_fast(sb + 2 + 8 * wsb);
    const uint8_t scb = sb[66 + wsb];
    const int ls0 = scb & 0xFu, ls1 = scb >> 4;
    int sumi0 = 0, sumi1 = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qv = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
        const uint32_t idx = qv & 0x1FFu;
        const uint2 grid_pos = reinterpret_cast<const uint2*>(lut)[idx];
        const uint32_t v = qv >> 9;
        const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
        const int gl = strata::hip_compat::apply_signs_nib_pos(grid_pos.x, sg);
        const int gh = strata::hip_compat::apply_signs_nib_pos(grid_pos.y, sg >> 4);
        if (l < 2) {
            sumi0 = STRATA_DP4A(gl, x8w[2 * l + 0], sumi0);
            sumi0 = STRATA_DP4A(gh, x8w[2 * l + 1], sumi0);
        } else {
            sumi1 = STRATA_DP4A(gl, x8w[2 * l + 0], sumi1);
            sumi1 = STRATA_DP4A(gh, x8w[2 * l + 1], sumi1);
        }
    }
    const int sumi = (__mul24(sumi0, ls0) + __mul24(sumi1, ls1) + (sumi0 + sumi1) / 2) / 4;
    const half dw = __ushort_as_half((unsigned short)dw_bits);
    return strata_scale_mul_f16(dw, ds) * (float)sumi;
}

// IQ2_S: 1 index byte + qh bits 8..9 per group, full sign byte per group, IQ2_XS scale form.
NEMOCHONK_IQ_DEV float dot_iq2s_sb_q8(const uint8_t* sb, int wsb, const int* x8w, half2 ds, const uint32_t* lut) {
    const uint16_t dw_bits = ld_u16_fast(sb);
    const uint32_t qs4 = ld_u32_fast(sb + 2 + 4 * wsb);
    const uint32_t sg4 = ld_u32_fast(sb + 34 + 4 * wsb);
    const uint8_t qhb = sb[66 + wsb];
    const uint8_t scb = sb[74 + wsb];
    const int ls0 = scb & 0xFu, ls1 = scb >> 4;
    int sumi0 = 0, sumi1 = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qs4 >> (8 * l)) & 0xFFu) | (uint32_t)((qhb << (8 - 2 * l)) & 0x300);
        const uint2 grid_pos = reinterpret_cast<const uint2*>(lut)[idx];
        const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
        const int gl = strata::hip_compat::apply_signs_nib_pos(grid_pos.x, sg);
        const int gh = strata::hip_compat::apply_signs_nib_pos(grid_pos.y, sg >> 4);
        if (l < 2) {
            sumi0 = STRATA_DP4A(gl, x8w[2 * l + 0], sumi0);
            sumi0 = STRATA_DP4A(gh, x8w[2 * l + 1], sumi0);
        } else {
            sumi1 = STRATA_DP4A(gl, x8w[2 * l + 0], sumi1);
            sumi1 = STRATA_DP4A(gh, x8w[2 * l + 1], sumi1);
        }
    }
    const int sumi = (__mul24(sumi0, ls0) + __mul24(sumi1, ls1) + (sumi0 + sumi1) / 2) / 4;
    const half dw = __ushort_as_half((unsigned short)dw_bits);
    return strata_scale_mul_f16(dw, ds) * (float)sumi;
}

// Compile-time specialized dispatcher for callers that hoist switch(code) outside inner loops.
template <int CODE>
NEMOCHONK_IQ_DEV float dot_sb_q8_t(const uint8_t* sb, int wsb, const int* x8w, half2 ds, const uint32_t* lut) {
    if constexpr (CODE == CODE_IQ3_XXS) return dot_iq3xxs_sb_q8(sb, wsb, x8w, ds, lut);
    else if constexpr (CODE == CODE_IQ3_S) return dot_iq3s_sb_q8(sb, wsb, x8w, ds, lut);
    else if constexpr (CODE == CODE_IQ2_XXS) return dot_iq2xxs_sb_q8(sb, wsb, x8w, ds, lut);
    else if constexpr (CODE == CODE_IQ2_XS) return dot_iq2xs_sb_q8(sb, wsb, x8w, ds, lut);
    else if constexpr (CODE == CODE_IQ2_S) return dot_iq2s_sb_q8(sb, wsb, x8w, ds, lut);
    else return 0.0f;
}

// Code dispatcher over the staged codebook (`lut`).
NEMOCHONK_IQ_DEV float dot_sb_q8(int code, const uint8_t* sb, int wsb, const int* x8w, half2 ds, const uint32_t* lut) {
    switch (code) {
        case CODE_IQ3_XXS: return dot_iq3xxs_sb_q8(sb, wsb, x8w, ds, lut);
        case CODE_IQ3_S:   return dot_iq3s_sb_q8(sb, wsb, x8w, ds, lut);
        case CODE_IQ2_XXS: return dot_iq2xxs_sb_q8(sb, wsb, x8w, ds, lut);
        case CODE_IQ2_XS:  return dot_iq2xs_sb_q8(sb, wsb, x8w, ds, lut);
        case CODE_IQ2_S:   return dot_iq2s_sb_q8(sb, wsb, x8w, ds, lut);
        default:           return 0.0f;
    }
}

// The code's global device codebook as a uint32 view (kernels stage it into shared before the dots).
NEMOCHONK_IQ_DEV const uint32_t* codebook_dev(int code) {
    switch (code) {
        case CODE_IQ3_XXS: return (const uint32_t*)::strata::quant::iq3xxs_grid;
        case CODE_IQ3_S:   return (const uint32_t*)::strata::quant::iq3s_grid;
        case CODE_IQ2_XXS: return (const uint32_t*)::strata::quant::iq2xxs_grid;
        case CODE_IQ2_XS:  return (const uint32_t*)::strata::quant::iq2xs_grid;
        case CODE_IQ2_S:   return (const uint32_t*)::strata::quant::iq2s_grid;
        default:           return nullptr;
    }
}

// Serial full-row q8 dot: nsb superblocks x 8 sections, `sbb` = the code's superblock byte count
// (numerics self-check + reference).
NEMOCHONK_IQ_DEV float dot_row_q8(int code, const uint8_t* rowp, int nsb, int sbb, const int* x8w, const half2* xd,
                            const uint32_t* lut) {
    float acc = 0.0f;
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * sbb;
        for (int b = 0; b < 8; ++b) {
            const int g = s * 8 + b;
            acc += dot_sb_q8(code, sb, b, x8w + 8 * g, xd[g], lut);
        }
    }
    return acc;
}
// ================================================================================================
// sdot4 grouped-path chunk decoder (gguf-sdot4, 25.12.). The K-major RDNA2 sdot4 kernels
// (k_expert_w1_r2_sdot4_km / k_expert_w2_r2_sdot4_km in ncx_expert_grouped_hip.inc) decode one 8-weight
// chunk per thread into 2 packed signed int8 words and dot it with int8 activations (v_dot4_i32_i8); the
// per-32 section scale is applied once per section like the native kernels' wsc. These helpers give the
// five IQ codes in exactly dequant_sb_host's arithmetic:
//   w_j = db * grid_j * (+-1): every grid byte is a small positive integer (iq3xxs 4..62, iq3s 1..15,
//   iq2* 8..43) -> signed int8 after the sign flip; the signs are ksigns_iq2xs through its carry-free
//   identity v ^ ((popc(v) & 1) << 7) (the 8th sign makes the minus count even); db = d * (1 + 2 ls) / 2^e
//   with e = 2 (IQ3_XXS), 0 (IQ3_S), 3 (IQ2_*) is exact in fp32 (d has 11 significant bits, (1 + 2 ls) 5).
//   IQ2_XS / IQ2_S carry TWO scales per section (chunks 0,1 -> db0, chunks 2,3 -> db1): the kernel combines
//   the two 16-weight half dots in integers (n0 * ci_lo + n1 * ci_hi, db_l = d * n_l / 8) and applies d / 8 once.
//   The decoded int8 words are the same bytes the EXPDEC dp4a dots (dot_*_sb_q8 above) feed to STRATA_DP4A.
// ================================================================================================
// per byte b: (sg4 bit b) ? -mag_b : mag_b, no cross-byte carry (-0 stays 0) == apply_signs_nib_pos(mag, sg4)
NEMOCHONK_IQ_DEV uint32_t iq_sign4(uint32_t mag, uint32_t sg4) {
    return ::strata::quant::iq_sign4(mag, sg4);
}
// ksigns_iq2xs[v7] without the table: the 8th sign bit makes the number of minus signs even
NEMOCHONK_IQ_DEV uint32_t iq_ksigns(uint32_t v7) { return ::strata::quant::iq_ksigns(v7); }

// Section scale of superblock sb (raw GGUF bytes), section ib32 (0..7): single-scale codes return db in
// `db` (exact fp32); the dual-scale codes return `packed` = d (fp16 bits) | n0 << 16 | n1 << 24 with
// db_l = d * n_l / 8 (n_l = 1 + 2 ls_l, chunks 0,1 -> n0, chunks 2,3 -> n1).
struct GgufSecScale { float db; uint32_t packed; };

NEMOCHONK_IQ_DEV GgufSecScale gguf_section_scale(int code, const uint8_t* sb, int ib32) {
    GgufSecScale s;
    s.db = 0.f;
    s.packed = 0u;
    const uint16_t dh = ld_u16_le(sb);
    const float d = fp16_bits_to_f32(dh);
    switch (code) {
        case CODE_IQ3_XXS: {
            const uint32_t aux = ld_u32_le(sb + 66 + 4 * ib32);
            s.db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            break;
        }
        case CODE_IQ3_S: {
            const uint8_t scb = sb[106 + (ib32 >> 1)];
            s.db = d * (float)(1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xFu)));
            break;
        }
        case CODE_IQ2_XXS: {
            const uint32_t aux1 = ld_u32_le(sb + 2 + 8 * ib32 + 4);
            s.db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            break;
        }
        case CODE_IQ2_XS: {
            const uint8_t scb = sb[66 + ib32];
            s.packed = (uint32_t)dh | ((uint32_t)(1 + 2 * (scb & 0xFu)) << 16) | ((uint32_t)(1 + 2 * (scb >> 4)) << 24);
            break;
        }
        case CODE_IQ2_S: {
            const uint8_t scb = sb[74 + ib32];
            s.packed = (uint32_t)dh | ((uint32_t)(1 + 2 * (scb & 0xFu)) << 16) | ((uint32_t)(1 + 2 * (scb >> 4)) << 24);
            break;
        }
        default: break;
    }
    return s;
}

// chunk lc (0..3) of section ib32 (0..7) of superblock sb -> 8 signed int8 weights: w0 = weights 8lc..8lc+3,
// w1 = 8lc+4..8lc+7 (little-endian bytes = dequant_sb_host's y[32 ib32 + 8 lc + j] / db, truncated to int8 exactly).
NEMOCHONK_IQ_DEV void gguf_chunk_to_i8(int code, const uint8_t* sb, int ib32, int lc, uint32_t& w0, uint32_t& w1) {
    switch (code) {
        case CODE_IQ3_XXS: {
            const uint32_t aux = ld_u32_le(sb + 66 + 4 * ib32);
            const uint32_t qpair = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const uint32_t sg = iq_ksigns((aux >> (7 * lc)) & 0x7Fu);
            w0 = iq_sign4(::strata::quant::iq3xxs_grid[qpair & 0xFFu], sg & 0xFu);
            w1 = iq_sign4(::strata::quant::iq3xxs_grid[qpair >> 8], sg >> 4);
            break;
        }
        case CODE_IQ3_S: {
            const uint8_t qhb = sb[66 + ib32];
            const uint32_t qpair = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const int i1 = (int)(qpair & 0xFFu) | (((int)qhb << (8 - 2 * lc)) & 0x100);
            const int i2 = (int)(qpair >> 8) | (((int)qhb << (7 - 2 * lc)) & 0x100);
            const uint32_t sg = sb[74 + 4 * ib32 + lc];
            w0 = iq_sign4(::strata::quant::iq3s_grid[i1], sg & 0xFu);
            w1 = iq_sign4(::strata::quant::iq3s_grid[i2], sg >> 4);
            break;
        }
        case CODE_IQ2_XXS: {
            const uint32_t aux0 = ld_u32_le(sb + 2 + 8 * ib32);
            const uint32_t aux1 = ld_u32_le(sb + 2 + 8 * ib32 + 4);
            const uint64_t g64 = ::strata::quant::iq2xxs_grid[(aux0 >> (8 * lc)) & 0xFFu];
            const uint32_t sg = iq_ksigns((aux1 >> (7 * lc)) & 0x7Fu);
            w0 = iq_sign4((uint32_t)g64, sg & 0xFu);
            w1 = iq_sign4((uint32_t)(g64 >> 32), sg >> 4);
            break;
        }
        case CODE_IQ2_XS: {
            const uint32_t qv = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const uint64_t g64 = ::strata::quant::iq2xs_grid[qv & 0x1FFu];
            const uint32_t sg = iq_ksigns(qv >> 9);
            w0 = iq_sign4((uint32_t)g64, sg & 0xFu);
            w1 = iq_sign4((uint32_t)(g64 >> 32), sg >> 4);
            break;
        }
        case CODE_IQ2_S: {
            const int idx = (int)sb[2 + 4 * ib32 + lc] | (((int)sb[66 + ib32] << (8 - 2 * lc)) & 0x300);
            const uint64_t g64 = ::strata::quant::iq2s_grid[idx];
            const uint32_t sg = sb[34 + 4 * ib32 + lc];
            w0 = iq_sign4((uint32_t)g64, sg & 0xFu);
            w1 = iq_sign4((uint32_t)(g64 >> 32), sg >> 4);
            break;
        }
        default:
            w0 = 0u;
            w1 = 0u;
            break;
    }
}

// Split load + decode helpers for software-pipelined RDNA2 K-major grouped sdot4 (bit-exact to gguf_chunk_to_i8 / gguf_section_scale).
struct GgufRawChunk { uint32_t r0, r1; };

NEMOCHONK_IQ_DEV GgufRawChunk gguf_load_raw_chunk(int code, const uint8_t* sb, int ib32, int lc) {
    NCX_IQ_GPTR gsb = (NCX_IQ_GPTR)sb;
    GgufRawChunk rc{0u, 0u};
    switch (code) {
        case CODE_IQ3_XXS:
            rc.r0 = ld_u32_fast(sb + 66 + 4 * ib32);
            rc.r1 = (uint32_t)ld_u16_fast(sb + 2 + 8 * ib32 + 2 * lc);
            break;
        case CODE_IQ3_S:
            rc.r0 = (uint32_t)gsb[66 + ib32] | ((uint32_t)gsb[74 + 4 * ib32 + lc] << 8) | ((uint32_t)gsb[106 + (ib32 >> 1)] << 16);
            rc.r1 = (uint32_t)ld_u16_fast(sb + 2 + 8 * ib32 + 2 * lc);
            break;
        case CODE_IQ2_XXS:
            rc.r0 = ld_u32_fast(sb + 2 + 8 * ib32);
            rc.r1 = ld_u32_fast(sb + 2 + 8 * ib32 + 4);
            break;
        case CODE_IQ2_XS:
            rc.r0 = (uint32_t)ld_u16_fast(sb + 2 + 8 * ib32 + 2 * lc);
            rc.r1 = (lc == 0) ? (uint32_t)gsb[66 + ib32] : 0u;
            break;
        case CODE_IQ2_S:
            rc.r0 = (uint32_t)gsb[2 + 4 * ib32 + lc] | ((uint32_t)gsb[66 + ib32] << 8) | ((uint32_t)gsb[34 + 4 * ib32 + lc] << 16);
            rc.r1 = (lc == 0) ? (uint32_t)gsb[74 + ib32] : 0u;
            break;
        default: break;
    }
    return rc;
}

NEMOCHONK_IQ_DEV void gguf_decode_raw_chunk(int code, GgufRawChunk rc, uint16_t dh, float d, int ib32, int lc,
                                            uint32_t& w0, uint32_t& w1, uint32_t& ws_bits) {
    ws_bits = 0u;
    switch (code) {
        case CODE_IQ3_XXS: {
            const uint32_t sg = iq_ksigns((rc.r0 >> (7 * lc)) & 0x7Fu);
            w0 = iq_sign4(::strata::quant::iq3xxs_grid[rc.r1 & 0xFFu], sg & 0xFu);
            w1 = iq_sign4(::strata::quant::iq3xxs_grid[rc.r1 >> 8], sg >> 4);
            if (lc == 0) ws_bits = __float_as_uint(d * (0.5f + (float)(rc.r0 >> 28)) * 0.5f);
            break;
        }
        case CODE_IQ3_S: {
            const uint32_t qhb = rc.r0 & 0xFFu;
            const uint32_t sg  = (rc.r0 >> 8) & 0xFFu;
            const int i1 = (int)(rc.r1 & 0xFFu) | (((int)qhb << (8 - 2 * lc)) & 0x100);
            const int i2 = (int)(rc.r1 >> 8)    | (((int)qhb << (7 - 2 * lc)) & 0x100);
            w0 = iq_sign4(::strata::quant::iq3s_grid[i1], sg & 0xFu);
            w1 = iq_sign4(::strata::quant::iq3s_grid[i2], sg >> 4);
            if (lc == 0) {
                const uint32_t scb = rc.r0 >> 16;
                ws_bits = __float_as_uint(d * (float)(1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xFu))));
            }
            break;
        }
        case CODE_IQ2_XXS: {
            const uint64_t g64 = ::strata::quant::iq2xxs_grid[(rc.r0 >> (8 * lc)) & 0xFFu];
            const uint32_t sg = iq_ksigns((rc.r1 >> (7 * lc)) & 0x7Fu);
            w0 = iq_sign4((uint32_t)g64, sg & 0xFu);
            w1 = iq_sign4((uint32_t)(g64 >> 32), sg >> 4);
            if (lc == 0) ws_bits = __float_as_uint(d * (0.5f + (float)(rc.r1 >> 28)) * 0.25f);
            break;
        }
        case CODE_IQ2_XS: {
            const uint64_t g64 = ::strata::quant::iq2xs_grid[rc.r0 & 0x1FFu];
            const uint32_t sg = iq_ksigns(rc.r0 >> 9);
            w0 = iq_sign4((uint32_t)g64, sg & 0xFu);
            w1 = iq_sign4((uint32_t)(g64 >> 32), sg >> 4);
            if (lc == 0) {
                const uint32_t scb = rc.r1;
                ws_bits = (uint32_t)dh | ((uint32_t)(1 + 2 * (scb & 0xFu)) << 16) | ((uint32_t)(1 + 2 * (scb >> 4)) << 24);
            }
            break;
        }
        case CODE_IQ2_S: {
            const uint32_t qhb = (rc.r0 >> 8) & 0xFFu;
            const uint32_t sg  = rc.r0 >> 16;
            const int idx = (int)(rc.r0 & 0xFFu) | (((int)qhb << (8 - 2 * lc)) & 0x300);
            const uint64_t g64 = ::strata::quant::iq2s_grid[idx];
            w0 = iq_sign4((uint32_t)g64, sg & 0xFu);
            w1 = iq_sign4((uint32_t)(g64 >> 32), sg >> 4);
            if (lc == 0) {
                const uint32_t scb = rc.r1;
                ws_bits = (uint32_t)dh | ((uint32_t)(1 + 2 * (scb & 0xFu)) << 16) | ((uint32_t)(1 + 2 * (scb >> 4)) << 24);
            }
            break;
        }
        default:
            w0 = 0u; w1 = 0u;
            break;
    }
}
#endif  // device

}  // namespace nemochonk::gguf_iq

// 1-release compatibility alias for legacy callers (retire in Phase 5).
namespace ncx = nemochonk;
