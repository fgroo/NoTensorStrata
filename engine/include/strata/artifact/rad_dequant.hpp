// include/strata/artifact/rad_dequant.hpp -- CPU scalar REFERENCE dequantiser (f32 out) for the
// .rad "plain" and "affine" schemes. This is the oracle the GPU kernel is checked against, not a
// kernel: clarity over speed, no SIMD, one float at a time, the same operation order as the donor
// so the floats come out bitwise equal.
//
// The value chain is opengfx1030/radiance core/format/encoding.cpp:230-374 (enc_decode_rows), here
// in our style; line cites are to that file at b4b11aba.
//
//   q = code [ -> table[code] | grid[code][k] ]       :324-344   codes TILED; table TABLE [1 x n];
//                                                          grid TABLE [entries x V], V = codes' block[1]
//   q = -q if signs                                   :345       signs TILED u1 [1 x 1]
//   q -= zero                                         :346       zero TILED
//   q *= scale * scale.1 * ...                        :347       every "scale" level, in level order
//   q -= min * min.1 * ...                            :348-352   every "min" level, product first
//   w = q . T^-1  per row                             :355-371   fwhtN (H_N once) | perm | givens
//
// Bit loading (sub-byte, odd-width) is rad_plugin.h:372-386 (rad_load_bits): element j of a b-bit
// row occupies bits [j*b, (j+1)*b) from bit 0 of the row's first byte, lowest bits first, every
// row starting on a byte (rad_encoding.h:33-36). dtype -> f32 is rad_plugin.h:439-467
// (rad_load_f32) and the conversions it calls (:176-215, :259-281, :357-369, :421-430).
//
// Out of scope, refused by name with a message: the "perm" and "givens" transforms unless trivially
// identity (perm: t.perm[j] == j for every j; givens: never -- its stages are a composition of
// rotations and no cheap test says identity), and every scheme but plain/affine (the reader
// already refuses those at open). Trellis (IQR-V2..V4) is a quantiser-private scheme and never
// reaches here.
#pragma once

#include "strata/artifact/rad_reader.hpp"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace strata::rad {

// Thrown by decode(); what() starts with "rad dequant: ".
struct DequantError : std::runtime_error {
    explicit DequantError(const std::string& what) : std::runtime_error("rad dequant: " + what) {}
};

/* ================================================================== dtype -> f32
 * The donor's conversions, re-expressed. Every widening is exact; nothing here rounds. */

inline uint16_t f32_to_bf16(float f) {               // lq_common.h:19 (RTNE, NaN stays NaN)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu))
        return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t h) {               // rad_plugin.h:176
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {                // rad_plugin.h:193
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (uint32_t)(h >> 10) & 0x1fu, m0 = (uint32_t)h & 0x3ffu;
    uint32_t m = m0, u;
    if (e == 0u) {
        if (m == 0u) u = s;
        else {
            int sh = 0;                               // subnormal: renormalise into f32's range
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e - 15u + 127u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// OCP fp8 e4m3 ("e4m3fn"): bias 7, no infinity, S1111111 the only NaN, max 448 (rad_plugin.h:259-281).
inline float fp8e4m3_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b >> 7) << 31, e = (uint32_t)(b >> 3) & 0xfu, m0 = (uint32_t)b & 0x7u;
    uint32_t m = m0, u;
    if (e == 0u) {
        if (m == 0u) u = s;
        else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | ((uint32_t)(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) u = s | 0x7fc00000u;
    else u = s | ((e - 7u + 127u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// fp8 e5m2: the top byte of an f16 (rad_plugin.h:331-333).
inline float fp8e5m2_to_f32(uint8_t b) { return f16_to_f32((uint16_t)((uint16_t)b << 8)); }

// OCP FP4 e2m1: 1-2-1, bias 1, all sixteen codes are numbers, max 6 (rad_plugin.h:357-360).
inline float fp4e2m1_to_f32(uint8_t nib) {
    static const float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    return (nib & 8u) ? -mag[nib & 7u] : mag[nib & 7u];
}

// OCP FP6, both forms (rad_plugin.h:363-369).
inline float fp6_to_f32(uint8_t c, int ebits) {
    const int mbits = 5 - ebits, bias = ebits == 2 ? 1 : 3;
    const int e = (c >> mbits) & ((1 << ebits) - 1), m = c & ((1 << mbits) - 1);
    const float frac = (float)m / (float)(1 << mbits);
    const float pow2 = e >= bias ? (float)(1 << (e - bias)) : 1.0f / (float)(1 << (bias - e));
    const float mag = e == 0 ? frac / (float)(1 << (bias - 1)) : (1.0f + frac) * pow2;
    return (c & 0x20) ? -mag : mag;
}

// OCP E8M0: 2^(e-127), 0xFF NaN, 0 is the one subnormal 2^-127 (rad_plugin.h:421-430).
inline float e8m0_to_f32(uint8_t e) {
    const uint32_t u = e == 0xffu ? 0x7fc00000u : e == 0u ? 0x00400000u : (uint32_t)e << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Signed widths from the dtype table; 0 for a dtype that is not a packed integer
// (rad_plugin.h:404-416, rad_dtype_packed_int).
inline int packed_int_bits(uint32_t dt, int* is_signed) {
    *is_signed = 0;
    switch (dt) {
        case RAD_I2: case RAD_I3: case RAD_I4: case RAD_I5: case RAD_I6: case RAD_I7:
            *is_signed = 1; return rad_dtype_bits(dt);
        case RAD_U1: case RAD_U2: case RAD_U3: case RAD_U4: case RAD_U5: case RAD_U6:
        case RAD_U7: case RAD_U9: case RAD_U10: case RAD_U11: case RAD_U12:
            return rad_dtype_bits(dt);
        default: return 0;
    }
}

// The bit stream: element `i` of a b-bit row occupies bits [i*b, (i+1)*b) from bit 0 of `base`,
// lowest first, so it may straddle a byte; the read touches only the bytes the element is in
// (rad_plugin.h:372-386, rad_load_bits).
inline uint32_t load_bits(const uint8_t* base, int bits, int64_t i) {
    const int64_t o = i * (int64_t)bits;
    const int64_t byte = o >> 3;
    const int sh = (int)(o & 7);
    uint32_t w = base[byte];
    if (sh + bits > 8) w |= (uint32_t)base[byte + 1] << 8;
    if (sh + bits > 16) w |= (uint32_t)base[byte + 2] << 16;
    return (w >> sh) & ((1u << bits) - 1u);
}

// Element `i` of a byte-aligned row as f32, whatever its dtype (rad_plugin.h:439-467). For
// sub-byte dtypes `i` counts elements from `base`, valid only within one row. Returns false for a
// dtype that cannot be read; callers treat that as a refusal, never as a value.
inline bool load_f32(const uint8_t* base, uint32_t dtype, int64_t i, float* out) {
    int sgn = 0;
    const int pb = packed_int_bits(dtype, &sgn);
    if (pb) {
        const uint32_t c = load_bits(base, pb, i);
        *out = sgn ? (float)((int32_t)(c ^ (1u << (pb - 1))) - (int32_t)(1u << (pb - 1))) : (float)c;
        return true;
    }
    switch (dtype) {
        case RAD_FP4E2M1: *out = fp4e2m1_to_f32((uint8_t)load_bits(base, 4, i)); return true;
        case RAD_FP6E2M3: *out = fp6_to_f32((uint8_t)load_bits(base, 6, i), 2); return true;
        case RAD_FP6E3M2: *out = fp6_to_f32((uint8_t)load_bits(base, 6, i), 3); return true;
        case RAD_E8M0:    *out = e8m0_to_f32(base[i]); return true;
        case RAD_U16:     { uint16_t u; std::memcpy(&u, base + i * 2, 2); *out = (float)u; return true; }
        case RAD_F32:     { std::memcpy(out, base + i * 4, 4); return true; }
        case RAD_F16:     { uint16_t u; std::memcpy(&u, base + i * 2, 2); *out = f16_to_f32(u); return true; }
        case RAD_BF16:    { uint16_t u; std::memcpy(&u, base + i * 2, 2); *out = bf16_to_f32(u); return true; }
        case RAD_F8E4M3:  *out = fp8e4m3_to_f32(base[i]); return true;
        case RAD_F8E5M2:  *out = fp8e5m2_to_f32(base[i]); return true;
        case RAD_I8:      *out = (float)((const int8_t*)base)[i]; return true;
        case RAD_U8:      *out = (float)base[i]; return true;
        case RAD_I4R:
        case RAD_I6R:     *out = (float)base[i]; return true;    // a cache row's bytes
        case RAD_I16:     { int16_t v;  std::memcpy(&v, base + i * 2, 2); *out = (float)v; return true; }
        case RAD_I32:     { int32_t v;  std::memcpy(&v, base + i * 4, 4); *out = (float)v; return true; }
        case RAD_U32:     { uint32_t v; std::memcpy(&v, base + i * 4, 4); *out = (float)v; return true; }
        case RAD_I64:     { int64_t v;  std::memcpy(&v, base + i * 8, 8); *out = (float)v; return true; }
        case RAD_BOOL:    *out = base[i] ? 1.0f : 0.0f; return true;
        default:          return false;
    }
}

/* ================================================================== the fwht
 * "fwhtN": T = H_N / N block-diagonally over groups of N columns, H_N the unnormalised Sylvester
 * Hadamard (entries +-1, H H = N I). Decoding applies H_N once (w = H v); the activation is rotated
 * by the unnormalised H_N with nothing folded at runtime: the 1/N lives in the stored scale
 * (rad_encoding.h:64-67). So the inverse here is the plain butterfly with NO division by N --
 * exactly the donor's fwht_inplace (encoding.cpp:32-40). */
inline void fwht_inplace(float* v, int64_t n) {       // encoding.cpp:32-40
    for (int64_t h = 1; h < n; h <<= 1)
        for (int64_t i = 0; i < n; i += h << 1)
            for (int64_t j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

/* ================================================================== one plane, read by (i, j)
 * A plane and the means to read element (i, j) of it as f32 -- the donor's `Rd` (encoding.cpp:73-84). */
struct PlaneRd {
    const uint8_t* data = nullptr;
    const RadEncPlane* d = nullptr;
    int64_t row_bytes = 0;        // bytes in one row of this plane
    int64_t rows = 0, cols = 0;   // elements
    explicit operator bool() const { return data != nullptr; }
    // Element (i, j) of the plane.
    float at(int64_t i, int64_t j) const {
        float v = 0.0f;
        load_f32(data + i * row_bytes, d->dtype, j, &v);
        return v;
    }
    // The element of a TILED plane covering logical (r, c): block [br x bc], 0 = the whole extent.
    float cover(int64_t r, int64_t c) const {
        return at(d->block[0] > 0 ? r / d->block[0] : 0, d->block[1] > 0 ? c / d->block[1] : 0);
    }
};

inline bool float_to_index(float q, int64_t limit, int64_t* out) {   // encoding.cpp:58-64
    if (!std::isfinite(q) || limit <= 0 || q < 0.0f || (double)q >= (double)limit) return false;
    const int64_t idx = (int64_t)q;
    if (idx < 0 || idx >= limit) return false;
    *out = idx;
    return true;
}

/* ================================================================== decode
 * The planes of one entry, resolved once. Build with `PlaneSet::make` after the reader has
 * validated the file; it never fails (every index was checked at open). */
struct PlaneSet {
    RadEncoding enc{};
    int64_t rows = 0, cols = 0;
    PlaneRd plane[RAD_ENC_MAX_PLANES];
    PlaneRd codes, grid, table, signs, zero, perm;
    std::vector<PlaneRd> scales, mins;
    int64_t V = 1;                 // values per code: 1, or the grid's width
    int64_t fw = 0;                // the N of "fwhtN", 0 when there is none
    bool is_perm = false, is_givens = false;
    std::string name;

    // Resolve every plane's geometry over the entry's [rows, cols] view (encoding.cpp:18-30, enc_view).
    static PlaneSet make(const EntryView& e) {
        PlaneSet s;
        s.enc = e.encoding();
        s.name = std::string(e.name);
        rad_enc_view(e.rank, e.shape, &s.rows, &s.cols);
        const RadEncoding& enc = s.enc;
        auto rd = [&](int idx) -> PlaneRd {
            PlaneRd r;
            if (idx < 0) return r;
            const PlaneView pv = e.plane((uint32_t)idx);
            r.data = pv.data;
            r.d = &enc.plane[idx];
            rad_enc_plane_dims(r.d, s.rows, s.cols, &r.rows, &r.cols);
            r.row_bytes = rad_enc_row_bytes(r.d->dtype, r.cols);
            return r;
        };
        s.codes = rd(0);
        s.grid = rd(rad_enc_find(&enc, "grid"));
        s.table = rd(rad_enc_find(&enc, "table"));
        s.signs = rd(rad_enc_find(&enc, "signs"));
        s.zero = rd(rad_enc_find(&enc, "zero"));
        for (int lv = 0;; ++lv) {
            const int i = rad_enc_find_level(&enc, "scale", lv);
            if (i < 0) break;
            s.scales.push_back(rd(i));
        }
        for (int lv = 0;; ++lv) {
            const int i = rad_enc_find_level(&enc, "min", lv);
            if (i < 0) break;
            s.mins.push_back(rd(i));
        }
        s.V = rad_enc_code_width(&enc);
        s.fw = rad_enc_fwht(&enc);
        s.is_perm = std::strcmp(enc.transform, "perm") == 0;
        s.is_givens = std::strcmp(enc.transform, "givens") == 0;
        s.perm = rd(s.is_perm ? rad_enc_find(&enc, "t.perm") : -1);
        return s;
    }
};

// Is this entry's transform one we can undo exactly on the CPU? "perm" is identity when t.perm[j]
// == j for every column j -- then (and only then) it undoes to nothing. "givens" is a composition
// of rotations with no cheap identity test, so it is refused by name. Fills `why` and returns false.
inline bool transform_supported(const PlaneSet& s, std::string* why) {
    if (s.is_givens) {
        if (why) *why = "transform 'givens' is not decoded by the reference dequantiser (entry '" + s.name + "')";
        return false;
    }
    if (s.is_perm) {
        if (!s.perm) {
            if (why) *why = "transform 'perm' without a t.perm table (entry '" + s.name + "')";
            return false;
        }
        if (s.perm.rows != 1 || s.perm.cols != s.cols) {
            if (why) *why = "a perm transform's table is not one entry a column (" + std::to_string(s.cols)
                            + ") for entry '" + s.name + "'";
            return false;
        }
        for (int64_t c = 0; c < s.cols; ++c) {
            int64_t to = 0;
            if (!float_to_index(s.perm.at(0, c), s.cols, &to)) {
                if (why) *why = "perm column " + std::to_string(c) + " has an out-of-range target (entry '" + s.name + "')";
                return false;
            }
            if (to != c) {
                if (why) *why = "transform 'perm' is not the identity (column " + std::to_string(c) + " -> "
                                + std::to_string(to) + "); the reference dequantiser undoes only a trivial perm (entry '"
                                + s.name + "')";
                return false;
            }
        }
    }
    if (s.fw > 0 && s.cols % s.fw != 0) {
        if (why) *why = "an fwht" + std::to_string(s.fw) + " transform does not divide a " + std::to_string(s.cols)
                        + "-column row (entry '" + s.name + "')";
        return false;
    }
    if (!s.codes.d || s.codes.row_bytes <= 0) {
        if (why) *why = "codes plane has an unreadable dtype (entry '" + s.name + "')";
        return false;
    }
    return true;
}

// A tcq_rb value: v * rt rounded to an integer, nearest even -- of the product as an f32 (rintf),
// or for a computed code (trellis.mad) of the exact product via one fma against 1.5 * 2^23
// (|v * rt| <= 127), matching lq_grid.cpp:1108-1110.
inline float tcq_rb_round(float v, float rt, bool fused) {
    return fused ? std::fma(v, rt, 12582912.0f) - 12582912.0f : std::rintf(v * rt);
}

// Compute one entry of a MAD-coded trellis LUT (lq_grid.cpp:1375-1381):
//   h = (((st & 0xFFFFFF) * (a & 0xFFFFFF)) + b) & (wide ? 0xFFFFFFFF : 0x3F3F3F3F)
//   val = sum_bytes(h) - (wide ? 510 : 126)
// Returns int8_t in [-127, 127] (caller guarantees params come from a valid MAD table).
inline int8_t tcq_mad_lut_entry(uint32_t st, uint32_t a, uint32_t b, bool wide) {
    const uint32_t h = (((st & 0xFFFFFFu) * (a & 0xFFFFFFu)) + b) & (wide ? 0xFFFFFFFFu : 0x3F3F3F3Fu);
    const int s = (int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) -
                  (wide ? 510 : 126);
    return (int8_t)s;
}

/* Decode logical rows [row0, row0 + rows) of a "trellis" entry (IQR-V2..V4) into `out`,
 * f32 [rows, cols], row-major. Matches opengfx1030/radiance libquant/lq_grid.cpp:1384-1486
 * (grid_tcq_decode) operation for operation:
 *   - tail-biting state seam seeded from the last c = ceil(L / bits) rows of each T-row run
 *   - optional scale.1 second-level scale rounded via bf16(l1 * l2)
 *   - optional rb > 1 int8-scale block max rounding via tcq_rb_round (fused iff trellis.mad)
 *   - optional scale.col f32 per 128 cols when rb == 1
 *   - optional fwhtN inverse per row (unnormalised Sylvester Hadamard)
 * Callers must pass full T-row runs (row0 % T == 0, and rows % T == 0 or row0 + rows == rows_all).
 * Returns false with `why` set on unsupported encodings, bad shapes, or short tail runs. */
inline bool decode_trellis_rows(const EntryView& e, int64_t row0, int64_t rows, float* out, std::string* why) {
    auto fail = [&](const std::string& msg) { if (why) *why = msg + " (entry '" + std::string(e.name) + "')"; return false; };
    const RadEncoding& enc = e.encoding();
    if (!rad_enc_is(&enc, "trellis")) return fail("scheme is not 'trellis'");
    int64_t rows_all = 0, cols = 0;
    rad_enc_view(e.rank, e.shape, &rows_all, &cols);

    const RadEncPlane* madp = rad_enc_plane(&enc, "trellis.mad");
    const RadEncPlane* cfp  = rad_enc_plane(&enc, "scale.col");
    const int nm = (madp ? 1 : 0) + (cfp ? 1 : 0);
    if (enc.n_planes - nm != 3 && enc.n_planes - nm != 4)
        return fail("trellis encoding expects 3 or 4 core planes");

    const RadEncPlane* cp  = &enc.plane[0];
    const RadEncPlane* sp  = rad_enc_plane(&enc, "scale");
    const RadEncPlane* s2p = rad_enc_plane(&enc, "scale.1");
    const RadEncPlane* tp  = rad_enc_plane(&enc, "trellis");
    if (!sp || !tp) return fail("trellis encoding missing 'scale' or 'trellis' table plane");

    int sg = 0;
    const int bits = cp->dtype == RAD_U8 ? 8
                   : (packed_int_bits(cp->dtype, &sg) > 0 && !sg ? rad_dtype_bits(cp->dtype) : 0);
    if (!bits || cp->kind != RAD_PLANE_TILED || cp->block[0] != 1 || cp->block[1] != 1 ||
        sp->kind != RAD_PLANE_TILED || sp->block[0] != 1 || sp->block[1] < 0 ||
        tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1 ||
        tp->block[0] < 1 || ((enc.n_planes - nm == 4) != (s2p != nullptr)))
        return fail("unsupported trellis plane layout or dtype");
    if (cfp && (cfp->kind != RAD_PLANE_TILED || cfp->dtype != RAD_F32 ||
                cfp->block[0] != 0 || cfp->block[1] != 128))
        return fail("unsupported trellis scale.col layout");
    if (s2p && (s2p->kind != RAD_PLANE_TILED || s2p->block[0] < 0 || s2p->block[1] < 0))
        return fail("unsupported trellis scale.1 layout");
    if (rows_all <= 0 || cols <= 0 || row0 < 0 || rows < 0 || row0 > rows_all || rows > rows_all - row0)
        return fail("invalid trellis row/col shape");

    const int64_t S = tp->extent[0];
    const int64_t T = tp->block[0];
    const int64_t bc = sp->block[1] ? sp->block[1] : cols;
    const int64_t rb = tp->block[1];
    if (S < 2 || S > (1LL << 16) || (S & (S - 1)) || rb < 1 || T % rb)
        return fail("invalid trellis state count S or row block rb/T");
    if (row0 % T || (rows % T && row0 + rows != rows_all))
        return fail("trellis decode requires aligned T-row runs (T=" + std::to_string(T) + ")");

    int L = 0;
    while (((int64_t)1 << L) < S) ++L;
    const int64_t c = (L + bits - 1) / bits;
    const int64_t fw = rad_enc_fwht(&enc);
    if (fw < 0 || (fw > 0 && cols % fw != 0))
        return fail("invalid trellis fwht transform");
    if (rows > 0 && std::min(row0 + rows, rows_all) - (row0 + (rows - 1) / T * T) < c)
        return fail("final trellis run is shorter than seam length c=" + std::to_string(c));

    const uint32_t mask = (uint32_t)(S - 1);
    const uint8_t* codes = e.plane(0).data;
    const uint8_t* scale = e.plane((uint32_t)(sp - enc.plane)).data;
    const int8_t* lut = reinterpret_cast<const int8_t*>(e.plane((uint32_t)(tp - enc.plane)).data);
    const float* cf = cfp ? reinterpret_cast<const float*>(e.plane((uint32_t)(cfp - enc.plane)).data) : nullptr;
    const uint8_t* s2 = s2p ? e.plane((uint32_t)(s2p - enc.plane)).data : nullptr;

    const int64_t nbc = (cols + bc - 1) / bc;
    const int64_t crow = rad_enc_row_bytes(cp->dtype, cols);
    const int64_t srow = rad_enc_row_bytes(sp->dtype, nbc);
    int64_t s2c = 1, s2rb = 0, s2cb = 0, s2row = 0;
    if (s2p) {
        s2rb = s2p->block[0];
        s2cb = s2p->block[1];
        s2c = s2cb > 0 ? (cols + s2cb - 1) / s2cb : 1;
        s2row = rad_enc_row_bytes(s2p->dtype, s2c);
    }
    auto block_scale = [&](int64_t r, int64_t j) -> float {
        float l1 = 0.0f;
        load_f32(scale + r * srow, sp->dtype, j / bc, &l1);
        if (!s2) return l1;
        const int64_t i2 = s2rb > 0 ? r / s2rb : 0;
        const int64_t j2 = s2cb > 0 ? j / s2cb : 0;
        float l2 = 0.0f;
        load_f32(s2 + i2 * s2row, s2p->dtype, j2, &l2);
        return bf16_to_f32(f32_to_bf16(l1 * l2));
    };

    const int64_t runs = (rows + T - 1) / T;
    const bool fused = (madp != nullptr);
    std::vector<float> bmax(rb > 1 ? (size_t)nbc : 0);
    std::vector<uint32_t> st((size_t)cols);
    for (int64_t ri = 0; ri < runs; ++ri) {
        const int64_t r0 = row0 + ri * T;
        const int64_t r1 = std::min(r0 + T, rows_all);
        std::fill(st.begin(), st.end(), 0u);
        for (int64_t t = r1 - c; t < r1; ++t)
            for (int64_t j = 0; j < cols; ++j)
                st[(size_t)j] = ((st[(size_t)j] << bits) | load_bits(codes + t * crow, bits, j)) & mask;
        for (int64_t r = r0; r < r1; ++r) {
            float* o = out + (r - row0) * cols;
            if (rb > 1 && r % rb == 0) {
                for (int64_t jb = 0; jb < nbc; ++jb) {
                    float m = 0.0f;
                    for (int64_t q = r; q < std::min(r + rb, rows_all); ++q)
                        m = std::max(m, block_scale(q, jb * bc));
                    bmax[(size_t)jb] = m;
                }
            }
            for (int64_t j = 0; j < cols; ++j) {
                st[(size_t)j] = ((st[(size_t)j] << bits) | load_bits(codes + r * crow, bits, j)) & mask;
                const float sr = block_scale(r, j);
                if (rb > 1) {
                    const float bm = bmax[(size_t)(j / bc)];
                    o[j] = bm > 0.0f ? tcq_rb_round((float)lut[st[(size_t)j]], sr / bm, fused) * bm : 0.0f;
                } else {
                    o[j] = (float)lut[st[(size_t)j]] * (cf ? sr * cf[j / 128] : sr);
                }
            }
            if (fw > 0)
                for (int64_t j = 0; j < cols; j += fw) fwht_inplace(o + j, fw);
        }
    }
    return true;
}

/* Decode logical rows [row0, row0 + n) of `e` into `out`, f32 [n, cols], row-major.
 * Dispatches plain/affine to the chain above and trellis (IQR-V2..V4) to decode_trellis_rows
 * (which requires aligned T-row runs). Returns false with `why` set on refusals. */
inline bool decode_rows(const EntryView& e, int64_t row0, int64_t n, float* out, std::string* why) {
    if (row0 < 0 || n < 0) { if (why) *why = "negative row range"; return false; }
    PlaneSet s = PlaneSet::make(e);
    if (row0 > s.rows || n > s.rows - row0) {
        if (why) *why = "rows [" + std::to_string(row0) + ", " + std::to_string(row0 + n) + ") outside the "
                        + std::to_string(s.rows) + "-row entry '" + s.name + "'";
        return false;
    }
    if (rad_enc_is(&s.enc, "trellis")) return decode_trellis_rows(e, row0, n, out, why);
    if (!rad_enc_is(&s.enc, "plain") && !rad_enc_is(&s.enc, "affine")) {
        if (why) *why = "scheme '" + std::string(s.enc.scheme) + "' is a quantiser's own; the reference dequantiser "
                        "decodes only plain, affine and trellis (entry '" + s.name + "')";
        return false;
    }
    if (!transform_supported(s, why)) return false;

    for (int64_t i = 0; i < n; ++i) {
        const int64_t r = row0 + i;
        float* o = out + i * s.cols;
        for (int64_t c = 0; c < s.cols; ++c) {
            float q;
            if (s.V > 1 || s.grid) {                                    // :324-332
                const int64_t vw = s.V > 1 ? s.V : 1;
                int64_t code = 0;
                if (!float_to_index(s.codes.at(r, c / vw), s.grid.rows, &code)) {
                    if (why) *why = "row " + std::to_string(r) + ": code is outside a " + std::to_string(s.grid.rows)
                                    + "-entry grid (entry '" + s.name + "')";
                    return false;
                }
                q = s.grid.at(code, c % vw);
            } else {
                q = s.codes.at(r, c);                                   // :334
                if (s.table) {                                          // :335-343
                    int64_t code = 0;
                    if (!float_to_index(q, s.table.cols, &code)) {
                        if (why) *why = "row " + std::to_string(r) + ": code is outside a " + std::to_string(s.table.cols)
                                        + "-entry table (entry '" + s.name + "')";
                        return false;
                    }
                    q = s.table.at(0, code);
                }
            }
            if (s.signs && s.signs.cover(r, c) != 0.0f) q = -q;         // :345
            if (s.zero) q -= s.zero.cover(r, c);                       // :346
            for (const PlaneRd& sc : s.scales) q *= sc.cover(r, c);    // :347
            if (!s.mins.empty()) {                                     // :348-352
                float m = 1.0f;
                for (const PlaneRd& mn : s.mins) m *= mn.cover(r, c);
                q -= m;
            }
            o[c] = q;                                                  // :353
        }
        if (s.fw > 0) {                                                // :355-356
            for (int64_t g = 0; g < s.cols; g += s.fw) fwht_inplace(o + g, s.fw);
        }
        // perm: only the identity reaches here (transform_supported), so there is nothing to undo.
        // givens: refused by name in transform_supported.
    }
    return true;
}

// Convenience: the whole entry, f32 [rows, cols] row-major.
inline std::vector<float> decode(const EntryView& e) {
    int64_t rows = 0, cols = 0;
    e.view(&rows, &cols);
    std::vector<float> out((size_t)rows * (size_t)cols);
    std::string why;
    if (!decode_rows(e, 0, rows, out.data(), &why)) throw DequantError(why);
    return out;
}

}  // namespace strata::rad
