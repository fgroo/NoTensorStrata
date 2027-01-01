// quant/codecs/iqr_mad_rdna2.cuh — Model-agnostic RDNA2 (gfx1030 / Wave32) narrow-MAD trellis codec.
// Header-only, zero STL/heap dependencies, zero -fgpu-rdc.
//
// Format facts verified bit-exact (5,505,024 / 5,505,024 floats, diffs=0) against
// opengfx1030/radiance (b4b11aba, Apache-2.0; see notices/RADIANCE-APACHE-2.0.txt)
// libquant/lq_grid.cpp:1384-1486 on Qwen4-35B-A3B-Radiance-IQ4R-V4:
//   - Scheme "trellis", state count S = 65536 (L = 16), rb = 1, transform = fwht128.
//   - Code widths B in {3, 4, 5} (u3, u4, u5).
//   - Narrow MAD codebook (trellis.mad = {a, b}, wide = false): zero 64 KiB LUT needed.
//       h = ((st * a) + b) & 0x3F3F3F3F
//       w = byte_sum(h) - 126          // int8 in [-126, +126]
//     On gfx103x, st < 2^16 and a < 2^24, so this compiles to 3 VALU ops:
//       v_mad_u32_u24 + v_and_b32 + v_dot4_i32_i8(h, 0x01010101, -126).
//
// Clean-room 16-row x 128-K tile layout (dword-major across Wave32 for perfect 128 B coalescing):
//   Each [16, 128] unit covers rows [rt*16, rt*16+16) and cols [kb*128, kb*128+128).
//   Lane l in [0..31] owns 4 consecutive columns c = kb*128 + l*4 + e (e = 0..3).
//   Within lane l's segment, column e occupies 16*B consecutive bits starting at e*16*B,
//   stored in REVERSE row order (q_rev = 0 -> row 15, q_rev = 15 -> row 0), LSB first.
//   Because grid_tcq_decode shifts `st` LEFT and ORs each row into the low B bits, reversing
//   rows puts each row's exact 16-bit trellis state at the contiguous bit slice
//   [q_rev*B, q_rev*B + 16) of (unit's column stream || prev_tile's column stream)!
//   For every B in {3, 4, 5} and every e in {0..3}, the continuation bits (16 - B <= 13 bits)
//   from prev_tile fit entirely inside a SINGLE dword of prev_tile.
//   Layout in memory: unit[nd][32] (uint32_t), where nd = 2*B (6, 8, or 10 dwords/lane).
//
// Dual build mode (matches e4m3_ue8m0_rdna2.cuh):
//   STRATA_IQR_MAD_PLAIN_HOST == 1: plain C++ host compiler (unit tests, loader repack).
//   STRATA_IQR_MAD_PLAIN_HOST == 0: HIP/CUDA front end (device kernels + host repack).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__) || defined(__hip__) || defined(__HIP__) || \
    defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_IQR_MAD_PLAIN_HOST 0
#include <hip/hip_runtime.h>
#define STRATA_IQR_MAD_HD __host__ __device__ __forceinline__
#define STRATA_IQR_MAD_DEV __device__ __forceinline__
#else
#define STRATA_IQR_MAD_PLAIN_HOST 1
#define STRATA_IQR_MAD_HD inline
#define STRATA_IQR_MAD_DEV inline
#endif

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
#define STRATA_IQR_MAD_SDOT4_HW 1
#else
#define STRATA_IQR_MAD_SDOT4_HW 0
#endif

#if defined(__clang__) || defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_IQR_MAD_UNROLL _Pragma("unroll")
#else
#define STRATA_IQR_MAD_UNROLL
#endif

namespace strata::quant::iqr_mad {

// Verified constants shared by all 5 sampled tensors of Qwen4-35B-A3B-Radiance-IQ4R-V4.
static constexpr uint32_t kIqrV4MadA = 0x00b5297bu;
static constexpr uint32_t kIqrV4MadB = 0x2545f491u;
static constexpr uint32_t kIqrNarrowMask = 0x3F3F3F3Fu;
static constexpr uint32_t kIqrStateBits = 16u;
static constexpr uint32_t kIqrStateMask = 0xFFFFu;
static constexpr uint32_t kIqrTileRows = 16u;
static constexpr uint32_t kIqrTileCols = 128u;
static constexpr uint32_t kIqrLaneCols = 4u;
static constexpr uint32_t kIqrWaveLanes = 32u;

template <uint32_t B>
struct Geometry {
    static_assert(B >= 2u && B <= 6u, "iqr_mad supports B in {2, 3, 4, 5, 6}");
    static constexpr uint32_t kBits = B;
    static constexpr uint32_t kColBits = 16u * B;                  // 48, 64, 80
    static constexpr uint32_t kLaneBits = 64u * B;                 // 192, 256, 320
    static constexpr uint32_t kND = 2u * B;                        // 6, 8, 10 dwords/lane
    static constexpr uint32_t kUnitDwords = kND * kIqrWaveLanes;   // 192, 256, 320 dwords/unit
    static constexpr uint32_t kUnitBytes = kUnitDwords * 4u;       // 768, 1024, 1280 bytes/unit
    static constexpr uint32_t kContBits = kIqrStateBits - B;       // 13, 12, 11
    static constexpr uint32_t kContShift = (kIqrStateBits + B - 1u) / B;  // ceil(16/B) = 6, 4, 4
    // Stream dwords for one column (kColBits + kContBits bits <= 91 bits -> <= 3 dwords).
    static constexpr uint32_t kColStreamDW = (15u * B + kIqrStateBits + 31u) / 32u;  // 2, 3, 3

    static constexpr uint32_t cont_pdw(uint32_t e) { return (e * kColBits) >> 5; }
    static constexpr uint32_t cont_pbit(uint32_t e) { return (e * kColBits) & 31u; }
    // Every column's continuation fits in ONE dword of prev_tile (max bit end: 16 + 13 = 29 <= 32).
    static_assert(cont_pbit(0u) + kContBits <= 32u && cont_pbit(1u) + kContBits <= 32u &&
                  cont_pbit(2u) + kContBits <= 32u && cont_pbit(3u) + kContBits <= 32u,
                  "continuation must fit in one dword");
};

// Runtime byte size of one [16, 128] tile unit for B in {3, 4, 5}.
STRATA_IQR_MAD_HD uint32_t unit_bytes(uint32_t B) {
    return 2u * B * kIqrWaveLanes * 4u;  // 768 (B=3), 1024 (B=4), 1280 (B=5)
}

// Bit helper matching rad_dequant.hpp::load_bits (LSB-first, row-byte-aligned).
STRATA_IQR_MAD_HD uint32_t load_bits_le(const uint8_t* row, uint32_t bits, int64_t col) {
    const int64_t o = col * (int64_t)bits;
    const int64_t byte = o >> 3;
    const int sh = (int)(o & 7);
    uint32_t w = row[byte];
    if (sh + (int)bits > 8) w |= (uint32_t)row[byte + 1] << 8;
    if (sh + (int)bits > 16) w |= (uint32_t)row[byte + 2] << 16;
    return (w >> sh) & ((1u << bits) - 1u);
}

// Zero-heap host helper: repack one row-major .rad codes plane [rows, cols] into [N/16, K/128, ND, 32]
// tiled units. Requires rows % 16 == 0, cols % 128 == 0, and B in {3, 4, 5}.
// `dst` must hold (rows / 16) * (cols / 128) * unit_bytes(B) bytes.
// Caller must zero `dst` or this function zeroes each unit before packing.
template <uint32_t B>
inline bool repack_matrix(const uint8_t* src_codes, int64_t src_row_bytes,
                          int64_t rows, int64_t cols, uint8_t* dst) {
    using G = Geometry<B>;
    if (!src_codes || !dst || rows <= 0 || cols <= 0) return false;
    if ((rows % (int64_t)kIqrTileRows) != 0 || (cols % (int64_t)kIqrTileCols) != 0) return false;
    const int64_t nrt = rows / (int64_t)kIqrTileRows;
    const int64_t nkb = cols / (int64_t)kIqrTileCols;
    uint32_t* out_base = reinterpret_cast<uint32_t*>(dst);

    for (int64_t rt = 0; rt < nrt; ++rt) {
        for (int64_t kb = 0; kb < nkb; ++kb) {
            uint32_t* unit_dw = out_base + (size_t)(rt * nkb + kb) * G::kUnitDwords;
            std::memset(unit_dw, 0, G::kUnitBytes);
            for (uint32_t lane = 0; lane < kIqrWaveLanes; ++lane) {
                uint32_t d[G::kND] = {};
                const int64_t c0 = kb * (int64_t)kIqrTileCols + (int64_t)lane * (int64_t)kIqrLaneCols;
                for (uint32_t e = 0; e < kIqrLaneCols; ++e) {
                    const uint32_t base_bit = e * G::kColBits;
                    for (uint32_t qr = 0; qr < kIqrTileRows; ++qr) {
                        // Reverse row order: qr = 0 stores row rt*16 + 15, qr = 15 stores row rt*16 + 0.
                        const int64_t r = rt * (int64_t)kIqrTileRows + (int64_t)(15u - qr);
                        const uint32_t code = load_bits_le(src_codes + r * src_row_bytes, B, c0 + (int64_t)e);
                        const uint32_t bo = base_bit + qr * B;
                        const uint32_t dw = bo >> 5;
                        const uint32_t sh = bo & 31u;
                        d[dw] |= (code << sh);
                        if (sh + B > 32u) d[dw + 1u] |= (code >> (32u - sh));
                    }
                }
                for (uint32_t i = 0; i < G::kND; ++i) {
                    unit_dw[i * kIqrWaveLanes + lane] = d[i];
                }
            }
        }
    }
    return true;
}

// Compute the previous tile index within a tail-biting T-row run (run_tiles = T / 16, power of 2).
STRATA_IQR_MAD_HD uint32_t prev_tile_in_run(uint32_t rt, uint32_t run_tiles) {
    return ((rt & (run_tiles - 1u)) == 0u) ? (rt + run_tiles - 1u) : (rt - 1u);
}

// Exact narrow-MAD decode: 16-bit trellis state -> signed int8 in [-126, +126].
// On gfx103x hardware: v_mad_u32_u24 + v_and_b32 + v_dot4_i32_i8(h, 0x01010101, -126).
STRATA_IQR_MAD_HD int32_t decode_mad_i8(uint32_t st, uint32_t a, uint32_t b) {
#if !STRATA_IQR_MAD_PLAIN_HOST && STRATA_IQR_MAD_SDOT4_HW
    uint32_t h;
    asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(h) : "v"(st & kIqrStateMask), "v"(a & 0xFFFFFFu), "v"(b));
    h &= kIqrNarrowMask;
    return __builtin_amdgcn_sdot4(static_cast<int>(h), 0x01010101, -126, false);
#else
    const uint32_t h = (((st & kIqrStateMask) * (a & 0xFFFFFFu)) + b) & kIqrNarrowMask;
    return (int32_t)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126;
#endif
}

// Unsigned narrow-MAD value: returns w + 126 in [0, 252] (saves nothing with sdot4's free -126
// accumulator, useful only if folding bias across K as -126 * sum_x).
STRATA_IQR_MAD_HD uint32_t decode_mad_u8(uint32_t st, uint32_t a, uint32_t b) {
#if !STRATA_IQR_MAD_PLAIN_HOST && STRATA_IQR_MAD_SDOT4_HW
    uint32_t h;
    asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(h) : "v"(st & kIqrStateMask), "v"(a & 0xFFFFFFu), "v"(b));
    h &= kIqrNarrowMask;
    return static_cast<uint32_t>(__builtin_amdgcn_sdot4(static_cast<int>(h), 0x01010101, 0, false));
#else
    const uint32_t h = (((st & kIqrStateMask) * (a & 0xFFFFFFu)) + b) & kIqrNarrowMask;
    return (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24);
#endif
}

STRATA_IQR_MAD_HD uint32_t pack_i8x4(int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
#if !STRATA_IQR_MAD_PLAIN_HOST && STRATA_IQR_MAD_SDOT4_HW
    const uint32_t p01 = __builtin_amdgcn_perm(static_cast<uint32_t>(v1), static_cast<uint32_t>(v0), 0x0C0C0400u);
    const uint32_t p23 = __builtin_amdgcn_perm(static_cast<uint32_t>(v3), static_cast<uint32_t>(v2), 0x0C0C0400u);
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
#else
    return (static_cast<uint32_t>(v0) & 0xFFu) |
           ((static_cast<uint32_t>(v1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(v2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
#endif
}

STRATA_IQR_MAD_HD int32_t dot4_i8(uint32_t a, uint32_t b, int32_t acc) {
#if STRATA_IQR_MAD_SDOT4_HW
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), acc, false);
#else
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        const int8_t bi = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
        s += (int32_t)ai * (int32_t)bi;
    }
    return s;
#endif
}

STRATA_IQR_MAD_HD uint32_t fshr32(uint32_t hi, uint32_t lo, uint32_t s) {
#if !STRATA_IQR_MAD_PLAIN_HOST && STRATA_IQR_MAD_SDOT4_HW
    return s == 0u ? lo : __builtin_amdgcn_alignbit(hi, lo, s);
#else
    return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

// Load one lane's dword-major [ND] segment + 4 continuation dwords from prev_tile.
// Each load across Wave32 is a perfectly coalesced 128 B cache-line transaction.
template <uint32_t B>
STRATA_IQR_MAD_HD void load_lane(const uint32_t* unit_dw, const uint32_t* prev_dw, uint32_t lane,
                                 uint32_t (&d)[Geometry<B>::kND], uint32_t (&p)[kIqrLaneCols]) {
    using G = Geometry<B>;
STRATA_IQR_MAD_UNROLL
    for (uint32_t i = 0; i < G::kND; ++i) d[i] = unit_dw[i * kIqrWaveLanes + lane];
STRATA_IQR_MAD_UNROLL
    for (uint32_t e = 0; e < kIqrLaneCols; ++e) p[e] = prev_dw[G::cont_pdw(e) * kIqrWaveLanes + lane];
}

// Extract one column's contiguous stream (16*B code bits followed by prev_tile's continuation bits).
template <uint32_t B>
STRATA_IQR_MAD_HD void build_col_stream(const uint32_t (&d)[Geometry<B>::kND], uint32_t pe,
                                        uint32_t e, uint32_t (&cw)[Geometry<B>::kColStreamDW]) {
    using G = Geometry<B>;
    const uint32_t start_bit = e * G::kColBits;
    const uint32_t end_bit = start_bit + G::kColBits;
    const uint32_t psh = G::cont_pbit(e);
    const uint32_t cont = pe >> psh;
STRATA_IQR_MAD_UNROLL
    for (uint32_t i = 0; i < G::kColStreamDW; ++i) {
        const uint32_t a = start_bit + 32u * i;
        if (a + 32u <= end_bit) {
            const uint32_t q = a >> 5;
            const uint32_t s = a & 31u;
            cw[i] = (s == 0u) ? d[q] : fshr32(d[q + 1u], d[q], s);
        } else if (a >= end_bit) {
            cw[i] = cont >> (a - end_bit);
        } else {
            const uint32_t n0 = end_bit - a;
            const uint32_t q = a >> 5;
            const uint32_t s = a & 31u;
            const uint32_t lo = (s + n0 <= 32u)
                                ? ((d[q] >> s) & ((1u << n0) - 1u))
                                : (fshr32(d[q + 1u], d[q], s) & ((1u << n0) - 1u));
            cw[i] = lo | (cont << n0);
        }
    }
}

// Decode a single row qr in [0..15] (reverse order: original row = rt*16 + (15 - qr)) into one
// packed int8x4 word. Lets streaming kernels avoid holding all 16 packed rows live in VGPRs.
template <uint32_t B>
STRATA_IQR_MAD_HD uint32_t decode_row_packed(const uint32_t (&cw)[kIqrLaneCols][Geometry<B>::kColStreamDW],
                                             uint32_t qr, uint32_t a, uint32_t b) {
    const uint32_t o = qr * B;
    const uint32_t idx = o >> 5;
    const uint32_t s = o & 31u;
    int32_t v[kIqrLaneCols];
STRATA_IQR_MAD_UNROLL
    for (uint32_t e = 0; e < kIqrLaneCols; ++e) {
        const uint32_t st = (s + kIqrStateBits <= 32u)
                            ? ((cw[e][idx] >> s) & kIqrStateMask)
                            : (fshr32(cw[e][idx + 1u], cw[e][idx], s) & kIqrStateMask);
        v[e] = decode_mad_i8(st, a, b);
    }
    return pack_i8x4(v[0], v[1], v[2], v[3]);
}

// Decode lane's 4 columns x 16 rows into packed int8x4 words `w[row]` (row 0..15 of tile,
// matching original row order: row = rt*16 + r).
template <uint32_t B>
STRATA_IQR_MAD_HD void decode_tile_16_packed(const uint32_t (&d)[Geometry<B>::kND],
                                             const uint32_t (&p)[kIqrLaneCols],
                                             uint32_t a, uint32_t b,
                                             uint32_t (&w)[kIqrTileRows]) {
    using G = Geometry<B>;
    uint32_t cw[kIqrLaneCols][G::kColStreamDW];
STRATA_IQR_MAD_UNROLL
    for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);

STRATA_IQR_MAD_UNROLL
    for (uint32_t qr = 0; qr < kIqrTileRows; ++qr) {
        w[15u - qr] = decode_row_packed<B>(cw, qr, a, b);
    }
}

// Accumulate one 16x128 tile unit directly into `acc[16]` (int32) against lane's 4 packed q8
// activation bytes (zero LDS, zero transpose). Used for decode/GEMV and unit parity checks.
template <uint32_t B>
STRATA_IQR_MAD_HD void unit_dot16_i8(const uint32_t* unit_dw, const uint32_t* prev_dw, uint32_t lane,
                                     uint32_t act_q8x4, uint32_t a, uint32_t b,
                                     int32_t (&acc)[kIqrTileRows]) {
    using G = Geometry<B>;
    uint32_t d[G::kND];
    uint32_t p[kIqrLaneCols];
    load_lane<B>(unit_dw, prev_dw, lane, d, p);
    uint32_t w[kIqrTileRows];
    decode_tile_16_packed<B>(d, p, a, b, w);
STRATA_IQR_MAD_UNROLL
    for (uint32_t r = 0; r < kIqrTileRows; ++r) {
        acc[r] = dot4_i8(w[r], act_q8x4, acc[r]);
    }
}

// Streaming variant: decodes and dots one row at a time (avoids holding w[16] live in VGPRs).
// Identical integer results to unit_dot16_i8<B> with lower register pressure on u4/u5.
template <uint32_t B>
STRATA_IQR_MAD_HD void unit_dot16_i8_stream(const uint32_t* unit_dw, const uint32_t* prev_dw,
                                            uint32_t lane, uint32_t act_q8x4, uint32_t a, uint32_t b,
                                            int32_t (&acc)[kIqrTileRows]) {
    using G = Geometry<B>;
    uint32_t d[G::kND];
    uint32_t p[kIqrLaneCols];
    load_lane<B>(unit_dw, prev_dw, lane, d, p);
    uint32_t cw[kIqrLaneCols][G::kColStreamDW];
STRATA_IQR_MAD_UNROLL
    for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);
STRATA_IQR_MAD_UNROLL
    for (uint32_t qr = 0; qr < kIqrTileRows; ++qr) {
        const uint32_t r = 15u - qr;
        const uint32_t wr = decode_row_packed<B>(cw, qr, a, b);
        acc[r] = dot4_i8(wr, act_q8x4, acc[r]);
    }
}

// Unnormalised Sylvester Hadamard transform over each 128-element chunk (no 1/128 factor; the
// scale lives in the .rad pack's stored scales). Host reference matching rad_dequant::fwht_inplace.
inline void fwht128_row_inplace(float* v, int64_t cols) {
    for (int64_t g = 0; g < cols; g += 128) {
        float* x = v + g;
        for (int64_t h = 1; h < 128; h <<= 1) {
            for (int64_t i = 0; i < 128; i += h << 1) {
                for (int64_t j = i; j < i + h; ++j) {
                    const float a = x[j], b = x[j + h];
                    x[j] = a + b;
                    x[j + h] = a - b;
                }
            }
        }
    }
}

// Standalone Wave32 RDNA2 kernels (NOT auto-compiled into default GGUF engine builds).
#if !STRATA_IQR_MAD_PLAIN_HOST

// Unnormalised FWHT-128 activation rotation: 1 warp per 128-element block (4 floats/lane),
// zero LDS. Must match .rad /fwht128 (NO 1/sqrt(128) or 1/128 scaling at runtime).
__global__ void k_fwht128_inplace(float* __restrict__ x, uint32_t n_blocks) {
    const uint32_t b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    float* p = x + (size_t)b * 128u;
    float r0 = p[lane];
    float r1 = p[lane + 32u];
    float r2 = p[lane + 64u];
    float r3 = p[lane + 96u];
#pragma unroll
    for (uint32_t h = 1u; h < 32u; h <<= 1) {
        const float o0 = __shfl_xor(r0, h, 32);
        const float o1 = __shfl_xor(r1, h, 32);
        const float o2 = __shfl_xor(r2, h, 32);
        const float o3 = __shfl_xor(r3, h, 32);
        const bool lo = (lane & h) == 0u;
        r0 = lo ? (r0 + o0) : (o0 - r0);
        r1 = lo ? (r1 + o1) : (o1 - r1);
        r2 = lo ? (r2 + o2) : (o2 - r2);
        r3 = lo ? (r3 + o3) : (o3 - r3);
    }
    // h = 32
    float t0 = r0 + r1, t1 = r0 - r1, t2 = r2 + r3, t3 = r2 - r3;
    // h = 64
    p[lane]       = t0 + t2;
    p[lane + 32u] = t1 + t3;
    p[lane + 64u] = t0 - t2;
    p[lane + 96u] = t1 - t3;
}

// Decode / single-token GEMV (streaming row decode, zero LDS, Wave32):
// One warp handles 16 output rows [blockIdx.x * 16, +16) across K = nkb * 128.
// HasColScale=true: f32 row_scale[N] * col_scale[nkb] (Q/K/V/SSM/MoE).
// HasColScale=false: bf16 block_scale[N * nkb] (attn_output bf16[1x128] path).
template <uint32_t B, bool HasColScale>
__global__ void k_iqr_mad_gemv_q8(const uint32_t* __restrict__ units,
                                  const uint32_t* __restrict__ act_q8x4,
                                  const float* __restrict__ act_scale,   // [nkb]
                                  const void* __restrict__ scale_ptr,    // f32[N] or uint16_t bf16[N*nkb]
                                  const float* __restrict__ col_scale,   // [nkb] when HasColScale
                                  float* __restrict__ out,               // [N]
                                  uint32_t nkb, uint32_t run_tiles, uint32_t a, uint32_t b) {
    using G = Geometry<B>;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rt = blockIdx.x;
    const uint32_t rp = prev_tile_in_run(rt, run_tiles);
    const uint32_t r0 = rt * kIqrTileRows;
    float fsum[kIqrTileRows];
#pragma unroll
    for (uint32_t r = 0; r < kIqrTileRows; ++r) fsum[r] = 0.0f;

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const uint32_t* u_cur = units + (size_t)(rt * nkb + kb) * G::kUnitDwords;
        const uint32_t* u_prv = units + (size_t)(rp * nkb + kb) * G::kUnitDwords;
        const uint32_t x4 = act_q8x4[(size_t)kb * kIqrWaveLanes + lane];
        int32_t acc[kIqrTileRows] = {};
        unit_dot16_i8_stream<B>(u_cur, u_prv, lane, x4, a, b, acc);
        if constexpr (HasColScale) {
            const float kscale = act_scale[kb] * col_scale[kb];
#pragma unroll
            for (uint32_t r = 0; r < kIqrTileRows; ++r)
                fsum[r] = fmaf(static_cast<float>(acc[r]), kscale, fsum[r]);
        } else {
            const float asc = act_scale[kb];
            const uint16_t* bsp = reinterpret_cast<const uint16_t*>(scale_ptr);
#pragma unroll
            for (uint32_t r = 0; r < kIqrTileRows; ++r) {
                const uint32_t bits = static_cast<uint32_t>(bsp[(size_t)(r0 + r) * nkb + kb]) << 16;
                fsum[r] = fmaf(static_cast<float>(acc[r]) * asc, __uint_as_float(bits), fsum[r]);
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0; r < kIqrTileRows; ++r) {
        float v = fsum[r];
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0u) {
            if constexpr (HasColScale) {
                const float* rsp = reinterpret_cast<const float*>(scale_ptr);
                out[r0 + r] = v * rsp[r0 + r];
            } else {
                out[r0 + r] = v;
            }
        }
    }
}

// Prefill tile GEMM (non-DPP v_dot4c_i32_i8, 2 KiB bank-conflict-free LDS):
//   blockDim = (32, 4) = 4 Wave32 warps (128 threads).
//   Each block computes 16 output rows [rt*16, +16) x (4 * MT_W) tokens (16 tokens for MT_W=4).
//   Cooperation: warp wy decodes ONLY 4 of the 16 weight rows into lds_w[r * 32 + lane] (2 KiB),
//   then all 4 warps read all 16 rows from lds_w and dot each against MT_W tokens in registers.
//   Total decode amortization: 4x (cooperative) * MT_W (reuse) = 16x for MT_W=4!
template <uint32_t B, bool HasColScale, uint32_t MT_W = 4u>
__global__ void k_iqr_mad_gemm_q8(const uint32_t* __restrict__ units,
                                  const uint32_t* __restrict__ act_q8x4,   // [n_tokens, nkb, 32]
                                  const float* __restrict__ act_scale,     // [n_tokens, nkb]
                                  const void* __restrict__ scale_ptr,      // f32[N] or bf16[N*nkb]
                                  const float* __restrict__ col_scale,     // [nkb] when HasColScale
                                  float* __restrict__ out,                 // [n_tokens, N]
                                  uint32_t n_tokens, uint32_t n_out, uint32_t nkb,
                                  uint32_t run_tiles, uint32_t a, uint32_t b) {
    using G = Geometry<B>;
    __shared__ uint32_t lds_w[kIqrTileRows * kIqrWaveLanes];  // 2 KiB, zero bank conflicts
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wy = threadIdx.y;                          // 0..3
    const uint32_t rt = blockIdx.x;
    const uint32_t rp = prev_tile_in_run(rt, run_tiles);
    const uint32_t r0 = rt * kIqrTileRows;
    const uint32_t tok0 = blockIdx.y * (4u * MT_W) + wy * MT_W;

    float fsum[kIqrTileRows][MT_W];
#pragma unroll
    for (uint32_t r = 0; r < kIqrTileRows; ++r)
#pragma unroll
        for (uint32_t t = 0; t < MT_W; ++t) fsum[r][t] = 0.0f;

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const uint32_t* u_cur = units + (size_t)(rt * nkb + kb) * G::kUnitDwords;
        const uint32_t* u_prv = units + (size_t)(rp * nkb + kb) * G::kUnitDwords;
        uint32_t d[G::kND], p[kIqrLaneCols], cw[kIqrLaneCols][G::kColStreamDW];
        load_lane<B>(u_cur, u_prv, lane, d, p);
#pragma unroll
        for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);
        // Each warp decodes 4 rows (wy*4 .. wy*4+3) into lds_w[r*32 + lane].
#pragma unroll
        for (uint32_t lr = 0; lr < 4u; ++lr) {
            const uint32_t r = wy * 4u + lr;
            lds_w[r * kIqrWaveLanes + lane] = decode_row_packed<B>(cw, 15u - r, a, b);
        }
        __syncthreads();

        uint32_t x4[MT_W];
#pragma unroll
        for (uint32_t t = 0; t < MT_W; ++t) {
            const uint32_t tk = tok0 + t;
            x4[t] = (tk < n_tokens) ? act_q8x4[((size_t)tk * nkb + kb) * kIqrWaveLanes + lane] : 0u;
        }
        const float cs = HasColScale ? col_scale[kb] : 1.0f;
#pragma unroll
        for (uint32_t r = 0; r < kIqrTileRows; ++r) {
            const uint32_t wr = lds_w[r * kIqrWaveLanes + lane];
            const float rs_bf = HasColScale ? 1.0f
                : __uint_as_float(static_cast<uint32_t>(
                      reinterpret_cast<const uint16_t*>(scale_ptr)[(size_t)(r0 + r) * nkb + kb]) << 16);
#pragma unroll
            for (uint32_t t = 0; t < MT_W; ++t) {
                const uint32_t tk = tok0 + t;
                const int32_t dot = dot4_i8(wr, x4[t], 0);
                if (tk < n_tokens) {
                    const float sc = act_scale[(size_t)tk * nkb + kb] * (HasColScale ? cs : rs_bf);
                    fsum[r][t] = fmaf(static_cast<float>(dot), sc, fsum[r][t]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0; r < kIqrTileRows; ++r) {
        const float rs = HasColScale ? reinterpret_cast<const float*>(scale_ptr)[r0 + r] : 1.0f;
#pragma unroll
        for (uint32_t t = 0; t < MT_W; ++t) {
            float v = fsum[r][t];
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1) v += __shfl_xor(v, off, 32);
            const uint32_t tk = tok0 + t;
            if (lane == 0u && tk < n_tokens) {
                out[(size_t)tk * n_out + (r0 + r)] = HasColScale ? (v * rs) : v;
            }
        }
    }
}


// Multi-token hoisted speculative decode (NC = 1..8, ZERO WMMA, ZERO LDS, ZERO spills):
//   - For NC <= 4: 1 warp per 16 rows (blockDim=(32,4) = 64 rows/block), fsum[16][NC] <= 64 VGPRs.
//   - For NC >= 5: 2 warps per 16 rows (8 rows/warp, blockDim=(32,4) = 32 rows/block), fsum[8][NC] <= 64 VGPRs.
//   Decodes each weight ONCE per kb and dots against all NC tokens via v_dot4c_i32_i8.
template <uint32_t B, bool HasColScale, uint32_t NC>
__global__ void __launch_bounds__(128, 2)
k_iqr_mad_gemv_q8_multi(const uint32_t* __restrict__ units,
                        const uint32_t* __restrict__ act_q8x4,   // [n_tokens, nkb, 32]
                        const float* __restrict__ act_scale,     // [n_tokens, nkb]
                        const void* __restrict__ scale_ptr,      // f32[N] or bf16[N*nkb]
                        const float* __restrict__ col_scale,     // [nkb] when HasColScale
                        float* __restrict__ out,                 // [n_tokens, N]
                        uint32_t n_tokens, uint32_t n_out, uint32_t nkb,
                        uint32_t run_tiles, uint32_t a, uint32_t b) {
    using G = Geometry<B>;
    constexpr bool SPLIT_HALF = (NC > 4u);
    constexpr uint32_t R_OWN = SPLIT_HALF ? 8u : 16u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wy = threadIdx.y;  // 0..3
    const uint32_t rt = SPLIT_HALF ? (blockIdx.x * 2u + (wy >> 1)) : (blockIdx.x * 4u + wy);
    const uint32_t half_id = SPLIT_HALF ? (wy & 1u) : 0u;
    const uint32_t r0 = rt * kIqrTileRows + half_id * R_OWN;
    if (r0 >= n_out) return;
    const uint32_t rp = prev_tile_in_run(rt, run_tiles);

    float fsum[R_OWN][NC];
#pragma unroll
    for (uint32_t r = 0; r < R_OWN; ++r)
#pragma unroll
        for (uint32_t t = 0; t < NC; ++t) fsum[r][t] = 0.0f;

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const uint32_t* u_cur = units + (size_t)(rt * nkb + kb) * G::kUnitDwords;
        const uint32_t* u_prv = units + (size_t)(rp * nkb + kb) * G::kUnitDwords;
        uint32_t d[G::kND], p[kIqrLaneCols], cw[kIqrLaneCols][G::kColStreamDW];
        load_lane<B>(u_cur, u_prv, lane, d, p);
#pragma unroll
        for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);

        uint32_t x4[NC];
        float asc[NC];
        const float cs = HasColScale ? col_scale[kb] : 1.0f;
#pragma unroll
        for (uint32_t t = 0; t < NC; ++t) {
            const bool live = (t < n_tokens);
            x4[t] = live ? act_q8x4[((size_t)t * nkb + kb) * kIqrWaveLanes + lane] : 0u;
            asc[t] = live ? (act_scale[(size_t)t * nkb + kb] * (HasColScale ? cs : 1.0f)) : 0.0f;
        }

        const uint16_t* bsp = reinterpret_cast<const uint16_t*>(scale_ptr);
#pragma unroll
        for (uint32_t lr = 0; lr < R_OWN; ++lr) {
            const uint32_t row_in_tile = half_id * R_OWN + lr;
            const uint32_t qr = 15u - row_in_tile;
            const uint32_t wr = decode_row_packed<B>(cw, qr, a, b);
            const float rs_bf = HasColScale ? 1.0f
                : __uint_as_float(static_cast<uint32_t>(bsp[(size_t)(r0 + lr) * nkb + kb]) << 16);
#pragma unroll
            for (uint32_t t = 0; t < NC; ++t) {
                const int32_t dot = dot4_i8(wr, x4[t], 0);
                const float sc = HasColScale ? asc[t] : (asc[t] * rs_bf);
                fsum[lr][t] = fmaf(static_cast<float>(dot), sc, fsum[lr][t]);
            }
        }
    }

    const float* rsp = reinterpret_cast<const float*>(scale_ptr);
#pragma unroll
    for (uint32_t lr = 0; lr < R_OWN; ++lr) {
        const float rs = HasColScale ? rsp[r0 + lr] : 1.0f;
#pragma unroll
        for (uint32_t t = 0; t < NC; ++t) {
            float v = fsum[lr][t];
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0u && t < n_tokens) {
                out[(size_t)t * n_out + (r0 + lr)] = HasColScale ? (v * rs) : v;
            }
        }
    }
}

// High-throughput NON-WMMA 64x64 LDS-tiled RDNA2 v_dot4c_i32_i8 Prefill GEMM:
//   - Block: 256 threads (8 Wave32 warps), Tile: 64 output rows x 64 tokens x 128 K (1 scale block).
//   - LDS: s_W[32][68] + s_X[32][68] + s_XS[64] + s_WS[64] = 17.5 KiB (zero bank conflicts on ds_read_b128).
//   - Stage 1: Waves 0..3 decode 4 trellis units (64x128) into s_W while Waves 4..7 cooperatively load
//     64x128 Q8 activations into s_X (64x weight decode amortization, 1x VRAM weight read).
//   - Stage 2: All 256 threads compute a 4x4 register micro-tile via 512 v_dot4c_i32_i8 instructions/kb
//     (4,096 INT8 ops/kb/thread) with pure int32 accumulation over all K=128 before a single FP32 scale FMA.
//   - Zero WMMA, zero warp reduction at epilogue, coalesced float4 stores, 0 spills on gfx1030/gfx1010.
template <uint32_t B, bool HasColScale>
__global__ void __launch_bounds__(256, 2)
k_iqr_mad_gemm_q8_tiled(const uint32_t* __restrict__ units,
                        const uint32_t* __restrict__ act_q8x4,   // [n_tokens, nkb, 32]
                        const float* __restrict__ act_scale,     // [n_tokens, nkb]
                        const void* __restrict__ scale_ptr,      // f32[N] or bf16[N*nkb]
                        const float* __restrict__ col_scale,     // [nkb] when HasColScale
                        float* __restrict__ out,                 // [n_tokens, N]
                        uint32_t n_tokens, uint32_t n_out, uint32_t nkb,
                        uint32_t run_tiles, uint32_t a, uint32_t b) {
    using G = Geometry<B>;
    constexpr uint32_t BN = 64u, BM = 64u, LDS_STRIDE = 68u;
    __shared__ alignas(16) uint32_t s_W[32u][LDS_STRIDE];
    __shared__ alignas(16) uint32_t s_X[32u][LDS_STRIDE];
    __shared__ float s_XS[BM];
    __shared__ float s_WS[BN];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..7
    const uint32_t rt0 = blockIdx.x * 4u;     // 4 trellis units = 64 rows
    const uint32_t r0 = rt0 * kIqrTileRows;
    const uint32_t tok0 = blockIdx.y * BM;

    // Thread's 4x4 output micro-tile: tr in {0,4..60}, tt in {0,4..60}.
    const uint32_t tr = (tid & 15u) * 4u;
    const uint32_t tt = (tid >> 4) * 4u;

    float fsum[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int t = 0; t < 4; ++t) fsum[r][t] = 0.0f;

    const uint32_t nrt = n_out / kIqrTileRows;
    const uint16_t* bsp = reinterpret_cast<const uint16_t*>(scale_ptr);

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        // Stage 1a: Waves 0..3 decode 4 trellis units (64 rows x 128 K) into s_W[k4][row].
        if (wave < 4u) {
            const uint32_t rt = rt0 + wave;
            if (rt < nrt) {
                const uint32_t rp = prev_tile_in_run(rt, run_tiles);
                const uint32_t* u_cur = units + (size_t)(rt * nkb + kb) * G::kUnitDwords;
                const uint32_t* u_prv = units + (size_t)(rp * nkb + kb) * G::kUnitDwords;
                uint32_t d[G::kND], p[kIqrLaneCols], cw[kIqrLaneCols][G::kColStreamDW];
                load_lane<B>(u_cur, u_prv, lane, d, p);
#pragma unroll
                for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);
#pragma unroll
                for (uint32_t qr = 0; qr < kIqrTileRows; ++qr) {
                    const uint32_t r = 15u - qr;
                    s_W[lane][wave * kIqrTileRows + r] = decode_row_packed<B>(cw, qr, a, b);
                }
            } else {
#pragma unroll
                for (uint32_t r = 0; r < kIqrTileRows; ++r) s_W[lane][wave * kIqrTileRows + r] = 0u;
            }
        } else {
            // Stage 1b: Waves 4..7 cooperatively load 64 tokens x 32 dwords (100% coalesced across Wave32).
            const uint32_t w4 = wave - 4u;  // 0..3, owns 16 tokens [w4*16 .. w4*16+15]
#pragma unroll
            for (uint32_t lt = 0; lt < 16u; ++lt) {
                const uint32_t t_loc = w4 * 16u + lt;
                const uint32_t tk = tok0 + t_loc;
                s_X[lane][t_loc] = (tk < n_tokens)
                    ? act_q8x4[((size_t)tk * nkb + kb) * kIqrWaveLanes + lane]
                    : 0u;
            }
        }
        // Stage 1c: Load per-token act_scale (and per-row bf16 block scale when !HasColScale).
        if (tid < BM) {
            const uint32_t tk = tok0 + tid;
            const float cs = HasColScale ? col_scale[kb] : 1.0f;
            s_XS[tid] = (tk < n_tokens) ? (act_scale[(size_t)tk * nkb + kb] * cs) : 0.0f;
        }
        if constexpr (!HasColScale) {
            if (tid >= BM && tid < BM + BN) {
                const uint32_t r_loc = tid - BM;
                const uint32_t r_glb = r0 + r_loc;
                s_WS[r_loc] = (r_glb < n_out)
                    ? __uint_as_float(static_cast<uint32_t>(bsp[(size_t)r_glb * nkb + kb]) << 16)
                    : 0.0f;
            }
        }
        __syncthreads();

        // Stage 2: 4x4 register-tiled v_dot4c_i32_i8 outer product over k4 = 0..31 (128 K).
        int32_t acc[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[r][t] = 0;

#pragma unroll 4
        for (uint32_t k4 = 0; k4 < 32u; ++k4) {
            const uint4 wv = *reinterpret_cast<const uint4*>(&s_W[k4][tr]);
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_X[k4][tt]);
            const uint32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t x[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    acc[r][t] = dot4_i8(w[r], x[t], acc[r][t]);
                }
            }
        }

        // Single FP32 scale FMA per 128-element block.
        const float4 xs4 = *reinterpret_cast<const float4*>(&s_XS[tt]);
        const float xs[4] = {xs4.x, xs4.y, xs4.z, xs4.w};
        if constexpr (HasColScale) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    fsum[r][t] = fmaf(static_cast<float>(acc[r][t]), xs[t], fsum[r][t]);
        } else {
            const float4 ws4 = *reinterpret_cast<const float4*>(&s_WS[tr]);
            const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    fsum[r][t] = fmaf(static_cast<float>(acc[r][t]) * xs[t], ws[r], fsum[r][t]);
        }
        __syncthreads();
    }

    // Coalesced float4 stores (4 consecutive output rows per token).
    const float* rsp = reinterpret_cast<const float*>(scale_ptr);
    float rs[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if constexpr (HasColScale) {
        if (r0 + tr + 3u < n_out) {
            const float4 rv = *reinterpret_cast<const float4*>(rsp + r0 + tr);
            rs[0] = rv.x; rs[1] = rv.y; rs[2] = rv.z; rs[3] = rv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t tk = tok0 + tt + (uint32_t)t;
        if (tk < n_tokens && r0 + tr + 3u < n_out) {
            const float4 ov = make_float4(fsum[0][t] * rs[0], fsum[1][t] * rs[1],
                                          fsum[2][t] * rs[2], fsum[3][t] * rs[3]);
            *reinterpret_cast<float4*>(out + (size_t)tk * n_out + (r0 + tr)) = ov;
        }
    }
}


// Ultra-high-throughput NON-WMMA 128x128 (8x8 register tile) RDNA2 v_dot4c_i32_i8 Prefill GEMM:
//   - Block: 256 threads (8 Wave32 warps), Tile: 128 output rows x 128 tokens x 128 K (1 scale block).
//   - LDS: exactly 32,768 B (s_W[32][128] + s_X[32][128], XOR-swizzled by k4&7 -> 0 bank conflicts,
//     fits 2 blocks/WGP = 16 waves/WGP).
//   - Stage 1: ALL 8 waves decode 8 trellis units (128 rows) AND load 128 tokens (16 tokens/wave,
//     100% coalesced across Wave32) -> 128x weight decode amortization!
//   - Stage 2: 8x8 register micro-tile: 4 ds_read_b128 feed 64 v_dot4c_i32_i8 (16 sdot4/ds_read_b128,
//     16,384 INT8 ops/kb/thread) with sched_barrier(0) pacing and exact int32 K=128 accumulation.
template <uint32_t B, bool HasColScale>
__global__ void __launch_bounds__(256, 2)
k_iqr_mad_gemm_q8_128x128(const uint32_t* __restrict__ units,
                          const uint32_t* __restrict__ act_q8x4,   // [n_tokens, nkb, 32]
                          const float* __restrict__ act_scale,     // [n_tokens, nkb]
                          const void* __restrict__ scale_ptr,      // f32[N] or bf16[N*nkb]
                          const float* __restrict__ col_scale,     // [nkb] when HasColScale
                          float* __restrict__ out,                 // [n_tokens, N]
                          uint32_t n_tokens, uint32_t n_out, uint32_t nkb,
                          uint32_t run_tiles, uint32_t a, uint32_t b) {
    using G = Geometry<B>;
    constexpr uint32_t BN = 128u, BM = 128u;
    __shared__ alignas(16) uint32_t s_W[32u][BN];
    __shared__ alignas(16) uint32_t s_X[32u][BM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..7
    const uint32_t rt0 = blockIdx.x * 8u;     // 8 trellis units = 128 rows
    const uint32_t r0 = rt0 * kIqrTileRows;
    const uint32_t tok0 = blockIdx.y * BM;

    // 16 row-groups (tr0 in 0..60, tr1 = tr0+64) x 16 tok-groups (tt0 in 0..60, tt1 = tt0+64) = 256 threads
    const uint32_t tr0 = (tid & 15u) * 4u;
    const uint32_t tr1 = tr0 + 64u;
    const uint32_t tt0 = (tid >> 4) * 4u;
    const uint32_t tt1 = tt0 + 64u;

    float fsum[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) fsum[r][t] = 0.0f;

    const uint32_t nrt = n_out / kIqrTileRows;
    const uint16_t* bsp = reinterpret_cast<const uint16_t*>(scale_ptr);
    const uint32_t lane_sw = (lane & 7u) << 2;

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        // Stage 1a: All 8 waves decode 8 trellis units (128 rows x 128 K) into XOR-swizzled s_W.
        const uint32_t rt = rt0 + wave;
        if (rt < nrt) {
            const uint32_t rp = prev_tile_in_run(rt, run_tiles);
            const uint32_t* u_cur = units + (size_t)(rt * nkb + kb) * G::kUnitDwords;
            const uint32_t* u_prv = units + (size_t)(rp * nkb + kb) * G::kUnitDwords;
            uint32_t d[G::kND], p[kIqrLaneCols], cw[kIqrLaneCols][G::kColStreamDW];
            load_lane<B>(u_cur, u_prv, lane, d, p);
#pragma unroll
            for (uint32_t e = 0; e < kIqrLaneCols; ++e) build_col_stream<B>(d, p[e], e, cw[e]);
#pragma unroll
            for (uint32_t qr = 0; qr < kIqrTileRows; ++qr) {
                const uint32_t r = wave * kIqrTileRows + (15u - qr);
                s_W[lane][r ^ lane_sw] = decode_row_packed<B>(cw, qr, a, b);
            }
        } else {
#pragma unroll
            for (uint32_t r = 0; r < kIqrTileRows; ++r)
                s_W[lane][(wave * kIqrTileRows + r) ^ lane_sw] = 0u;
        }
        // Stage 1b: All 8 waves cooperatively load 128 tokens (16 tokens/wave, coalesced across Wave32).
#pragma unroll
        for (uint32_t lt = 0; lt < 16u; ++lt) {
            const uint32_t t_loc = wave * 16u + lt;
            const uint32_t tk = tok0 + t_loc;
            s_X[lane][t_loc ^ lane_sw] = (tk < n_tokens)
                ? act_q8x4[((size_t)tk * nkb + kb) * kIqrWaveLanes + lane]
                : 0u;
        }
        __syncthreads();

        // Stage 2: 8x8 register-tiled v_dot4c_i32_i8 outer product over k4 = 0..31 (128 K).
        int32_t acc[8][8];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[r][t] = 0;

#pragma unroll 1
        for (uint32_t k4 = 0; k4 < 32u; k4 += 2u) {
            const uint32_t sw0 = (k4 & 7u) << 2;
            const uint32_t sw1 = ((k4 + 1u) & 7u) << 2;
            const uint4 wa0 = *reinterpret_cast<const uint4*>(&s_W[k4][tr0 ^ sw0]);
            const uint4 wb0 = *reinterpret_cast<const uint4*>(&s_W[k4][tr1 ^ sw0]);
            const uint4 xa0 = *reinterpret_cast<const uint4*>(&s_X[k4][tt0 ^ sw0]);
            const uint4 xb0 = *reinterpret_cast<const uint4*>(&s_X[k4][tt1 ^ sw0]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const uint4 wa1 = *reinterpret_cast<const uint4*>(&s_W[k4 + 1u][tr0 ^ sw1]);
            const uint4 wb1 = *reinterpret_cast<const uint4*>(&s_W[k4 + 1u][tr1 ^ sw1]);
            const uint4 xa1 = *reinterpret_cast<const uint4*>(&s_X[k4 + 1u][tt0 ^ sw1]);
            const uint4 xb1 = *reinterpret_cast<const uint4*>(&s_X[k4 + 1u][tt1 ^ sw1]);
            const uint32_t w0[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wb0.x, wb0.y, wb0.z, wb0.w};
            const uint32_t x0[8] = {xa0.x, xa0.y, xa0.z, xa0.w, xb0.x, xb0.y, xb0.z, xb0.w};
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[r][t] = dot4_i8(w0[r], x0[t], acc[r][t]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const uint32_t w1[8] = {wa1.x, wa1.y, wa1.z, wa1.w, wb1.x, wb1.y, wb1.z, wb1.w};
            const uint32_t x1[8] = {xa1.x, xa1.y, xa1.z, xa1.w, xb1.x, xb1.y, xb1.z, xb1.w};
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[r][t] = dot4_i8(w1[r], x1[t], acc[r][t]);
        }

        // Single FP32 scale FMA per 128-element block (L1-cached broadcast loads).
        const float cs = HasColScale ? col_scale[kb] : 1.0f;
        float xs[8];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t tk0 = tok0 + tt0 + (uint32_t)t;
            const uint32_t tk1 = tok0 + tt1 + (uint32_t)t;
            xs[t]     = (tk0 < n_tokens) ? (act_scale[(size_t)tk0 * nkb + kb] * cs) : 0.0f;
            xs[t + 4] = (tk1 < n_tokens) ? (act_scale[(size_t)tk1 * nkb + kb] * cs) : 0.0f;
        }
        if constexpr (HasColScale) {
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    fsum[r][t] = fmaf(static_cast<float>(acc[r][t]), xs[t], fsum[r][t]);
        } else {
            float ws[8];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t rg0 = r0 + tr0 + (uint32_t)r;
                const uint32_t rg1 = r0 + tr1 + (uint32_t)r;
                ws[r]     = (rg0 < n_out) ? __uint_as_float(static_cast<uint32_t>(bsp[(size_t)rg0 * nkb + kb]) << 16) : 0.0f;
                ws[r + 4] = (rg1 < n_out) ? __uint_as_float(static_cast<uint32_t>(bsp[(size_t)rg1 * nkb + kb]) << 16) : 0.0f;
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    fsum[r][t] = fmaf(static_cast<float>(acc[r][t]) * xs[t], ws[r], fsum[r][t]);
        }
        __syncthreads();
    }

    const float* rsp = reinterpret_cast<const float*>(scale_ptr);
    float rs[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    if constexpr (HasColScale) {
        if (r0 + tr0 + 3u < n_out) {
            const float4 rv = *reinterpret_cast<const float4*>(rsp + r0 + tr0);
            rs[0] = rv.x; rs[1] = rv.y; rs[2] = rv.z; rs[3] = rv.w;
        }
        if (r0 + tr1 + 3u < n_out) {
            const float4 rv = *reinterpret_cast<const float4*>(rsp + r0 + tr1);
            rs[4] = rv.x; rs[5] = rv.y; rs[6] = rv.z; rs[7] = rv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t tk = tok0 + (t < 4 ? (tt0 + (uint32_t)t) : (tt1 + (uint32_t)(t - 4)));
        if (tk < n_tokens) {
            if (r0 + tr0 + 3u < n_out) {
                *reinterpret_cast<float4*>(out + (size_t)tk * n_out + (r0 + tr0)) =
                    make_float4(fsum[0][t] * rs[0], fsum[1][t] * rs[1], fsum[2][t] * rs[2], fsum[3][t] * rs[3]);
            }
            if (r0 + tr1 + 3u < n_out) {
                *reinterpret_cast<float4*>(out + (size_t)tk * n_out + (r0 + tr1)) =
                    make_float4(fsum[4][t] * rs[4], fsum[5][t] * rs[5], fsum[6][t] * rs[6], fsum[7][t] * rs[7]);
            }
        }
    }
}

#endif  // !STRATA_IQR_MAD_PLAIN_HOST

}  // namespace strata::quant::iqr_mad
