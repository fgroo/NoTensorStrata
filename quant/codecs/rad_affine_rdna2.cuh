// quant/codecs/rad_affine_rdna2.cuh — Full non-WMMA RDNA2 (gfx1030 / gfx1010, Wave32) codec suite
// for all non-trellis .rad IQR quant forms:
//   1. IQ8R-128:      i8 * bf16[1x128] (/fwht128 or unrotated)
//   2. IQ8R-256:      i8 * u8[1x256] * bf16[1x*] (/fwht128, 256-group high-speed prefill)
//   3. Signed iN:     iN * bf16[1x128] (N in 2..7, sign-extended to int8x4)
//   4. Asym uN-zero:  (uN - z) * bf16[1x128] (N in 2..7, exact dot(c,x) - z*sum(x) identity)
//   5. Scalar LUT:    table=i8{1x2^N} (N in 2..4 via zero-LDS v_perm_b32)
//   6. Vector Grid:   grid=i8{E x 4} (E in 256..4096, packed int8x4 codeword lookup)
//
// Paired with quant/codecs/iqr_mad_rdna2.cuh (trellis B in 2..6), this delivers complete .rad
// quant coverage without WMMA: zero spills, Wave32 v_dot4c_i32_i8 (SDOT4) multi-token decode
// (NC=1..8) and 128x128 8x8 XOR-swizzled LDS prefill GEMM (32 KiB LDS -> 2 blocks/WGP).
#pragma once

#include "iqr_mad_rdna2.cuh"

#include <cstdint>

namespace strata::quant::rad_affine {

using strata::quant::iqr_mad::dot4_i8;
using strata::quant::iqr_mad::pack_i8x4;

enum class RadAffineKind : uint32_t {
    Iq8r128     = 0u,  // i8, bf16[1x128]
    Iq8r256     = 1u,  // i8, u8[1x256] * bf16[1x*]
    SignedBit   = 2u,  // iN (N=2..7), bf16[1x128]
    AsymBit     = 3u,  // (uN - zero), bf16[1x128]
    ScalarLut4  = 4u,  // u4 -> table[16] int8 (zero-LDS v_perm_b32)
    VecGrid8    = 5u,  // u8 -> grid[256][4] packed int8x4
    VecGrid12   = 6u,  // u12 -> grid[4096][4] packed int8x4
};

inline uint32_t packed_row_dwords(uint32_t cols, uint32_t bits) {
    return (cols * bits + 31u) / 32u;
}

inline void pack_bits_row_u32(const uint8_t* src_packed_bytes, uint32_t cols, uint32_t bits, uint32_t* dst_dw) {
    const uint32_t ndw = packed_row_dwords(cols, bits);
    const uint32_t nbytes = (cols * bits + 7u) / 8u;
    std::memset(dst_dw, 0, (size_t)ndw * 4u);
    std::memcpy(dst_dw, src_packed_bytes, nbytes);
}

STRATA_IQR_MAD_HD uint32_t extract_bits_le(const uint32_t* row_dw, uint32_t bit_off, uint32_t nbits) {
    const uint32_t dw = bit_off >> 5;
    const uint32_t sh = bit_off & 31u;
    const uint32_t mask = (nbits == 32u) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
    uint32_t v = row_dw[dw] >> sh;
    if (sh + nbits > 32u) v |= row_dw[dw + 1u] << (32u - sh);
    return v & mask;
}

template <uint32_t B>
STRATA_IQR_MAD_HD uint32_t unpack_sbit4_to_i8x4(uint32_t raw4) {
    static_assert(B >= 2u && B <= 7u, "SignedBit supports B in 2..7");
    constexpr uint32_t M = (1u << B) - 1u;
    constexpr int32_t SH = 32 - (int32_t)B;
    const int32_t v0 = static_cast<int32_t>((raw4 & M) << SH) >> SH;
    const int32_t v1 = static_cast<int32_t>(((raw4 >> B) & M) << SH) >> SH;
    const int32_t v2 = static_cast<int32_t>(((raw4 >> (2u * B)) & M) << SH) >> SH;
    const int32_t v3 = static_cast<int32_t>(((raw4 >> (3u * B)) & M) << SH) >> SH;
    return pack_i8x4(v0, v1, v2, v3);
}

template <uint32_t B>
STRATA_IQR_MAD_HD uint32_t unpack_ubit4_to_u8x4(uint32_t raw4) {
    static_assert(B >= 2u && B <= 7u, "AsymBit supports B in 2..7");
    constexpr uint32_t M = (1u << B) - 1u;
    return ((raw4) & M) | (((raw4 >> B) & M) << 8) | (((raw4 >> (2u * B)) & M) << 16) | (((raw4 >> (3u * B)) & M) << 24);
}

// Zero-LDS 4-bit scalar codebook lookup (16 int8 entries packed in t0..t3) via 1-cycle v_perm_b32!
STRATA_IQR_MAD_HD uint32_t lut16_i8x4(uint32_t idx4_bytes, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
#if !STRATA_IQR_MAD_PLAIN_HOST && STRATA_IQR_MAD_SDOT4_HW
    const uint32_t sel = idx4_bytes & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel);
    const uint32_t hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = __builtin_amdgcn_perm(0xFFFFFFFFu, 0u, (idx4_bytes >> 1) & 0x04040404u);
    return (lo & ~msk) | (hi & msk);
#else
    const uint32_t tbl[4] = {t0, t1, t2, t3};
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t id = (idx4_bytes >> (8 * i)) & 15u;
        const uint32_t bv = (tbl[id >> 2] >> (8u * (id & 3u))) & 0xFFu;
        out |= (bv << (8 * i));
    }
    return out;
#endif
}

STRATA_IQR_MAD_HD uint32_t unpack_lut4_to_i8x4(uint32_t raw16, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t idx4 = (raw16 & 0x000Fu) | ((raw16 & 0x00F0u) << 4)
                        | ((raw16 & 0x0F00u) << 8) | ((raw16 & 0xF000u) << 12);
    return lut16_i8x4(idx4, t0, t1, t2, t3);
}

#if !STRATA_IQR_MAD_PLAIN_HOST

struct RadAffineDesc {
    const uint32_t* codes;       // packed row-major weight codes
    const uint16_t* bf16_scale;  // [N, nkb] for 128-group, or [N] row scale for Iq8r256
    const uint8_t*  u8_scale;    // [N, nkb/2] for Iq8r256, else nullptr
    const uint8_t*  zero_u8;     // [N, nkb] for AsymBit, else nullptr
    const uint32_t* grid_i8x4;   // [E] packed int8x4 for VecGrid8 / VecGrid12, else nullptr
    uint32_t        lut4[4];     // 16 int8 entries for ScalarLut4
    uint32_t        row_dw;      // uint32_t stride per row in `codes`
};

template <RadAffineKind Kind, uint32_t B>
__device__ __forceinline__ uint32_t decode_affine_lane(const RadAffineDesc& d, uint32_t row, uint32_t kb, uint32_t lane) {
    const uint32_t* rptr = d.codes + (size_t)row * d.row_dw;
    if constexpr (Kind == RadAffineKind::Iq8r128 || Kind == RadAffineKind::Iq8r256) {
        return rptr[kb * 32u + lane];
    } else if constexpr (Kind == RadAffineKind::SignedBit) {
        return unpack_sbit4_to_i8x4<B>(extract_bits_le(rptr, (kb * 128u + lane * 4u) * B, 4u * B));
    } else if constexpr (Kind == RadAffineKind::AsymBit) {
        return unpack_ubit4_to_u8x4<B>(extract_bits_le(rptr, (kb * 128u + lane * 4u) * B, 4u * B));
    } else if constexpr (Kind == RadAffineKind::ScalarLut4) {
        const uint32_t dw = rptr[kb * 16u + (lane >> 1)];
        return unpack_lut4_to_i8x4((lane & 1u) ? (dw >> 16) : (dw & 0xFFFFu), d.lut4[0], d.lut4[1], d.lut4[2], d.lut4[3]);
    } else if constexpr (Kind == RadAffineKind::VecGrid8) {
        const uint32_t dw = rptr[kb * 8u + (lane >> 2)];
        return d.grid_i8x4[(dw >> ((lane & 3u) * 8u)) & 0xFFu];
    } else {
        return d.grid_i8x4[extract_bits_le(rptr, (kb * 32u + lane) * 12u, 12u)];
    }
}

template <RadAffineKind Kind>
__device__ __forceinline__ float load_affine_scale(const RadAffineDesc& d, uint32_t row, uint32_t kb, uint32_t nkb) {
    if constexpr (Kind == RadAffineKind::Iq8r256) {
        return __uint_as_float(static_cast<uint32_t>(d.bf16_scale[row]) << 16)
             * static_cast<float>(d.u8_scale[(size_t)row * (nkb >> 1) + (kb >> 1)]);
    } else {
        return __uint_as_float(static_cast<uint32_t>(d.bf16_scale[(size_t)row * nkb + kb]) << 16);
    }
}

template <RadAffineKind Kind, uint32_t B, uint32_t NC>
__global__ void __launch_bounds__(128, 4)
k_rad_affine_gemv_q8(RadAffineDesc desc,
                     const uint32_t* __restrict__ act_q8x4,
                     const float* __restrict__ act_scale,
                     float* __restrict__ out,
                     uint32_t n_tokens, uint32_t n_out, uint32_t nkb) {
    constexpr uint32_t R = 2u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wy = threadIdx.y;
    const uint32_t r0 = (blockIdx.x * 4u + wy) * R;
    if (r0 >= n_out) return;

    float fsum[R][NC];
#pragma unroll
    for (uint32_t r = 0; r < R; ++r)
#pragma unroll
        for (uint32_t t = 0; t < NC; ++t) fsum[r][t] = 0.0f;

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        uint32_t w[R];
        float ws[R];
        int32_t zp[R];
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t row = (r0 + r < n_out) ? (r0 + r) : r0;
            w[r] = decode_affine_lane<Kind, B>(desc, row, kb, lane);
            ws[r] = load_affine_scale<Kind>(desc, row, kb, nkb);
            zp[r] = (Kind == RadAffineKind::AsymBit) ? static_cast<int32_t>(desc.zero_u8[(size_t)row * nkb + kb]) : 0;
        }
#pragma unroll
        for (uint32_t t = 0; t < NC; ++t) {
            if (t >= n_tokens) break;
            const uint32_t x4 = act_q8x4[((size_t)t * nkb + kb) * 32u + lane];
            const float asc = act_scale[(size_t)t * nkb + kb];
            const int32_t xsum = (Kind == RadAffineKind::AsymBit) ? dot4_i8(0x01010101u, x4, 0) : 0;
#pragma unroll
            for (uint32_t r = 0; r < R; ++r) {
                int32_t dot = dot4_i8(w[r], x4, 0);
                if constexpr (Kind == RadAffineKind::AsymBit) dot -= zp[r] * xsum;
                fsum[r][t] = fmaf(static_cast<float>(dot) * asc, ws[r], fsum[r][t]);
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
        if (r0 + r >= n_out) break;
#pragma unroll
        for (uint32_t t = 0; t < NC; ++t) {
            float v = fsum[r][t];
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0u && t < n_tokens) out[(size_t)t * n_out + (r0 + r)] = v;
        }
    }
}

template <RadAffineKind Kind, uint32_t B>
__global__ void __launch_bounds__(256, 1)
k_rad_affine_gemm_q8_128x128(RadAffineDesc desc,
                             const uint32_t* __restrict__ act_q8x4,
                             const float* __restrict__ act_scale,
                             float* __restrict__ out,
                             uint32_t n_tokens, uint32_t n_out, uint32_t nkb) {
    constexpr uint32_t BN = 128u, BM = 128u;
    __shared__ alignas(16) uint32_t s_W[32u][BN];
    __shared__ alignas(16) uint32_t s_X[32u][BM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t r0 = blockIdx.x * BN;
    const uint32_t tok0 = blockIdx.y * BM;
    const uint32_t tr0 = (tid & 15u) * 4u, tr1 = tr0 + 64u;
    const uint32_t tt0 = (tid >> 4) * 4u, tt1 = tt0 + 64u;
    const uint32_t lane_sw = (lane & 7u) << 2;

    float fsum[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) fsum[r][t] = 0.0f;

    for (uint32_t kb = 0; kb < nkb; ++kb) {
#pragma unroll 2
        for (uint32_t lr = 0; lr < 16u; ++lr) {
            const uint32_t r_loc = wave * 16u + lr;
            const uint32_t r_glb = r0 + r_loc;
            s_W[lane][r_loc ^ lane_sw] = (r_glb < n_out)
                ? decode_affine_lane<Kind, B>(desc, r_glb, kb, lane) : 0u;
        }
#pragma unroll 2
        for (uint32_t lt = 0; lt < 16u; ++lt) {
            const uint32_t t_loc = wave * 16u + lt;
            const uint32_t tk = tok0 + t_loc;
            s_X[lane][t_loc ^ lane_sw] = (tk < n_tokens)
                ? act_q8x4[((size_t)tk * nkb + kb) * 32u + lane] : 0u;
        }
        __syncthreads();

        int32_t acc[8][8];
        int32_t xsum[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) xsum[t] = 0;
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[r][t] = 0;

#pragma unroll 1
        for (uint32_t k4 = 0; k4 < 32u; ++k4) {
            const uint32_t sw = (k4 & 7u) << 2;
            const uint4 wa = *reinterpret_cast<const uint4*>(&s_W[k4][tr0 ^ sw]);
            const uint4 wb = *reinterpret_cast<const uint4*>(&s_W[k4][tr1 ^ sw]);
            const uint4 xa = *reinterpret_cast<const uint4*>(&s_X[k4][tt0 ^ sw]);
            const uint4 xb = *reinterpret_cast<const uint4*>(&s_X[k4][tt1 ^ sw]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const uint32_t wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            if constexpr (Kind == RadAffineKind::AsymBit) {
#pragma unroll
                for (int t = 0; t < 8; ++t) xsum[t] = dot4_i8(0x01010101u, xv[t], xsum[t]);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[r][t] = dot4_i8(wv[r], xv[t], acc[r][t]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }

        float xs[8], ws[8];
        int32_t zp[8];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t tk0 = tok0 + tt0 + (uint32_t)t, tk1 = tok0 + tt1 + (uint32_t)t;
            xs[t]     = (tk0 < n_tokens) ? act_scale[(size_t)tk0 * nkb + kb] : 0.0f;
            xs[t + 4] = (tk1 < n_tokens) ? act_scale[(size_t)tk1 * nkb + kb] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t rg0 = r0 + tr0 + (uint32_t)r, rg1 = r0 + tr1 + (uint32_t)r;
            ws[r]     = (rg0 < n_out) ? load_affine_scale<Kind>(desc, rg0, kb, nkb) : 0.0f;
            ws[r + 4] = (rg1 < n_out) ? load_affine_scale<Kind>(desc, rg1, kb, nkb) : 0.0f;
            zp[r]     = (Kind == RadAffineKind::AsymBit && rg0 < n_out) ? static_cast<int32_t>(desc.zero_u8[(size_t)rg0 * nkb + kb]) : 0;
            zp[r + 4] = (Kind == RadAffineKind::AsymBit && rg1 < n_out) ? static_cast<int32_t>(desc.zero_u8[(size_t)rg1 * nkb + kb]) : 0;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                int32_t dval = acc[r][t];
                if constexpr (Kind == RadAffineKind::AsymBit) dval -= zp[r] * xsum[t];
                fsum[r][t] = fmaf(static_cast<float>(dval) * xs[t], ws[r], fsum[r][t]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t tk = tok0 + (t < 4 ? (tt0 + (uint32_t)t) : (tt1 + (uint32_t)(t - 4)));
        if (tk < n_tokens) {
            if (r0 + tr0 + 3u < n_out)
                *reinterpret_cast<float4*>(out + (size_t)tk * n_out + (r0 + tr0)) =
                    make_float4(fsum[0][t], fsum[1][t], fsum[2][t], fsum[3][t]);
            if (r0 + tr1 + 3u < n_out)
                *reinterpret_cast<float4*>(out + (size_t)tk * n_out + (r0 + tr1)) =
                    make_float4(fsum[4][t], fsum[5][t], fsum[6][t], fsum[7][t]);
        }
    }
}

template <RadAffineKind Kind, uint32_t B>
inline void launch_rad_affine_linear_q8(const RadAffineDesc& desc,
                                        const uint32_t* act_q8x4, const float* act_scale,
                                        float* out, uint32_t n_tokens, uint32_t n_out, uint32_t nkb,
                                        hipStream_t stream) {
    if (n_tokens == 0u || n_out == 0u || nkb == 0u) return;
    if (n_tokens <= 8u) {
        const dim3 grid((n_out + 7u) / 8u), block(32u, 4u);
        switch (n_tokens) {
            case 1u: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 1u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 1u, n_out, nkb); break;
            case 2u: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 2u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 2u, n_out, nkb); break;
            case 3u: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 3u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 3u, n_out, nkb); break;
            case 4u: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 4u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 4u, n_out, nkb); break;
            case 5u: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 5u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 5u, n_out, nkb); break;
            case 6u: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 6u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 6u, n_out, nkb); break;
            case 7u: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 7u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 7u, n_out, nkb); break;
            default: hipLaunchKernelGGL((k_rad_affine_gemv_q8<Kind, B, 8u>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, 8u, n_out, nkb); break;
        }
    } else {
        const dim3 grid((n_out + 127u) / 128u, (n_tokens + 127u) / 128u), block(256u);
        hipLaunchKernelGGL((k_rad_affine_gemm_q8_128x128<Kind, B>), grid, block, 0, stream, desc, act_q8x4, act_scale, out, n_tokens, n_out, nkb);
    }
}

#endif  // !STRATA_IQR_MAD_PLAIN_HOST

}  // namespace strata::quant::rad_affine
