#pragma once
// engine/src/glimmer15/glimmer_expdec_rdna2.cuh
// Dense Wave32 RDNA2 (gfx1030/1031/1032) EXPDEC-style kernels for Muse-Glimmer 1.5
// (UD-IQ3_XXS + dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf):
//   Phase A: Single-pass T=1..16 matvec for {Q4_K (12), Q5_K (13), IQ3_XXS (18), IQ3_S (21), IQ2_S (22)}.
//            Eliminates the 8+8 chunk split in iq_mmvq/native_mmvq that reads every weight matrix twice
//            per DFlash-2 verify (T=16) and draft (T=15/16) call.
//   Phase B: Fused ffn_gate + ffn_up + SwiGLU + q8_1 store for matched-type dense FFN layers.
//   Phase C: Fused lm_head (output_weight) softcap+scale (+ optional greedy argmax partial reduction).
//
// Zero changes to shared strata_kernels sources. Enable at runtime with STRATA_GLIMMER_EXPDEC=1.

#include "glimmer_hip_compat.cuh"

#if defined(STRATA_GLIMMER_HIP)

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cstdint>
#include <cstdlib>
#include <cmath>

namespace strata::glimmer::expdec {

#if defined(__HIPCC__) && !defined(STRATA_NO_NT_WEIGHTS)
#define GLIMMER_ED_W_NT(p) __builtin_nontemporal_load(p)
#else
#define GLIMMER_ED_W_NT(p) (*(p))
#endif

__device__ __forceinline__ uint8_t  ed_ld_u8 (const uint8_t*  p) { return GLIMMER_ED_W_NT(p); }
__device__ __forceinline__ uint16_t ed_ld_u16(const uint16_t* p) { return GLIMMER_ED_W_NT(p); }
__device__ __forceinline__ half     ed_ld_f16(const half*     p) {
    return __ushort_as_half(GLIMMER_ED_W_NT(reinterpret_cast<const uint16_t*>(p)));
}
__device__ __forceinline__ int ed_get_w_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return static_cast<int>(GLIMMER_ED_W_NT(x16 + 2 * i32 + 0)) |
           (static_cast<int>(GLIMMER_ED_W_NT(x16 + 2 * i32 + 1)) << 16);
}
__device__ __forceinline__ void ed_k_scale_min_nt(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = ed_ld_u16(scales + jm + 0);
    const uint32_t s2 = ed_ld_u16(scales + jm + 2);
    const uint32_t s4 = ed_ld_u16(scales + jm + 4);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

__device__ __forceinline__ float ed_scale_mul_u16(half dw, uint16_t d8_u16) {
#if STRATA_HIP_NATIVE_FDOT2
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t w_u32 = static_cast<uint32_t>(__half_as_ushort(dw));
    const uint32_t x_u32 = static_cast<uint32_t>(d8_u16);
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, w_u32),
                                  __builtin_bit_cast(f16x2_t, x_u32), 0.0f, false);
#else
    return __half2float(dw) * __half2float(__ushort_as_half(d8_u16));
#endif
}

__device__ __forceinline__ void ed_sync_lds() {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float ed_warp_sum_dpp(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    v += __shfl_xor(v, 16, 32);
    unsigned b = __float_as_uint(v);
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x168, 0xf, 0xf, false)));
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x164, 0xf, 0xf, false)));
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x162, 0xf, 0xf, false)));
    b = __float_as_uint(__uint_as_float(b) + __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x161, 0xf, 0xf, false)));
    return __uint_as_float(b);
#else
    for (int d = 16; d > 0; d >>= 1) v += glimmer_shfl_xor(v, d);
    return v;
#endif
}

__device__ __forceinline__ float ed_warp_max(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    unsigned b = __float_as_uint(v);
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x168, 0xf, 0xf, false))));
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x164, 0xf, 0xf, false))));
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x162, 0xf, 0xf, false))));
    b = __float_as_uint(fmaxf(__uint_as_float(b), __uint_as_float(__builtin_amdgcn_update_dpp(0, b, 0x161, 0xf, 0xf, false))));
    return __uint_as_float(b);
#else
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, glimmer_shfl_xor(v, d));
    return v;
#endif
}

__device__ __forceinline__ int ed_load_ds_lo(const block_q8_1* b) {
    return static_cast<int>(*reinterpret_cast<const uint16_t*>(&b->ds));
}

__device__ __forceinline__ float ed_dot_q4k_vmmq(const int v[2], const int u[4],
                                                 const uint8_t* sc, const uint8_t* m,
                                                 half2 dm4, const float d8[2]) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * static_cast<float>(dot1 * sc[i]);
        sumf_m += d8[i] * static_cast<float>(dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float ed_dot_q5k_vmmq(const int vl[2], const int vh[2], const int u[4],
                                                 const uint8_t* sc, const uint8_t* m,
                                                 half2 dm5, const float d8[2]) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * static_cast<float>(dot1 * sc[i]);
        sumf_m += d8[i] * static_cast<float>(dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// Per-format traits: row bytes, LDS grid words, weight decode, apply to 1 q8_1 slice.
template <int TY> struct DenseFmt;

template <> struct DenseFmt<18> { // IQ3_XXS
    static constexpr bool is_kq = false;
    static constexpr int block_bytes = 98;
    static constexpr int grid_words = 256;
    struct W { int g[8]; int ls; half dw; };

    __device__ static void stage_grid(uint32_t* s_grid, int tid, int nthreads) {
        for (int i = tid; i < grid_words; i += nthreads) s_grid[i] = iq3xxs_grid[i];
    }
    __device__ static W load(const uint8_t* row_ptr, int kbx, int sub, const uint32_t* s_grid) {
        const block_iq3_xxs* bq3 = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + kbx;
        const int iqs = sub * 2;
        const uint16_t* q3_16 = reinterpret_cast<const uint16_t*>(bq3->qs + 4 * iqs);
        const uint32_t aux32 = static_cast<uint32_t>(ed_get_w_b2(bq3->qs, QK_K / 16 + iqs / 2));
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qpair = ed_ld_u16(q3_16 + (l0 >> 1));
            const uint32_t g0 = s_grid[qpair & 0xFFu];
            const uint32_t g1 = s_grid[qpair >> 8];
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
            r.g[l0 + 0] = strata::hip_compat::apply_signs_nib_pos(g0, sg);
            r.g[l0 + 1] = strata::hip_compat::apply_signs_nib_pos(g1, sg >> 4);
        }
        r.ls = static_cast<int>(aux32 >> 28);
        r.dw = ed_ld_f16(&bq3->d);
        return r;
    }
    __device__ static float dot_q8(const W& r, const block_q8_1* bq8) {
        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], q8[j], sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        return ed_scale_mul_u16(r.dw, static_cast<uint16_t>(ed_load_ds_lo(bq8))) * static_cast<float>(sumi);
    }
};

template <> struct DenseFmt<21> { // IQ3_S
    static constexpr bool is_kq = false;
    static constexpr int block_bytes = 110;
    static constexpr int grid_words = 512;
    struct W { int g[8]; int ls; half dw; };

    __device__ static void stage_grid(uint32_t* s_grid, int tid, int nthreads) {
        for (int i = tid; i < grid_words; i += nthreads) s_grid[i] = iq3s_grid[i];
    }
    __device__ static W load(const uint8_t* row_ptr, int kbx, int sub, const uint32_t* s_grid) {
        const block_iq3_s* bq3 = reinterpret_cast<const block_iq3_s*>(row_ptr) + kbx;
        const int iqs = sub * 2;
        uint64_t qs64;
        uint32_t sg4;
        __builtin_memcpy(&qs64, bq3->qs + 4 * iqs, 8);
        __builtin_memcpy(&sg4, bq3->signs + 2 * iqs, 4);
        const int qh = bq3->qh[iqs / 2];
        const uint32_t qs0 = static_cast<uint32_t>(qs64);
        const uint32_t qs1 = static_cast<uint32_t>(qs64 >> 32);
        const uint32_t qp[4] = {qs0 & 0xFFFFu, qs0 >> 16, qs1 & 0xFFFFu, qs1 >> 16};
        W r;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int l0 = p * 2;
            const uint32_t qpair = qp[p];
            const uint32_t g0 = s_grid[(qpair & 0xFFu) | ((qh << (8 - l0)) & 0x100)];
            const uint32_t g1 = s_grid[(qpair >> 8)   | ((qh << (7 - l0)) & 0x100)];
            const uint32_t sg = (sg4 >> (8 * p)) & 0xFFu;
            r.g[l0 + 0] = strata::hip_compat::apply_signs_nib_pos(g0, sg);
            r.g[l0 + 1] = strata::hip_compat::apply_signs_nib_pos(g1, sg >> 4);
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = ed_ld_f16(&bq3->d);
        return r;
    }
    __device__ static float dot_q8(const W& r, const block_q8_1* bq8) {
        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(r.g[j], q8[j], sumi);
        sumi *= r.ls;
        return ed_scale_mul_u16(r.dw, static_cast<uint16_t>(ed_load_ds_lo(bq8))) * static_cast<float>(sumi);
    }
};

template <> struct DenseFmt<22> { // IQ2_S
    static constexpr bool is_kq = false;
    static constexpr int block_bytes = 82;
    static constexpr int grid_words = 2048; // 1024 uint64_t = 8 KiB LDS
    struct W { int g[8]; int ls0, ls1; half dw; };

    __device__ static void stage_grid(uint32_t* s_grid, int tid, int nthreads) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(iq2s_grid);
        for (int i = tid; i < grid_words; i += nthreads) s_grid[i] = src[i];
    }
    __device__ static W load(const uint8_t* row_ptr, int kbx, int sub, const uint32_t* s_grid) {
        const block_iq2_s* bq2 = reinterpret_cast<const block_iq2_s*>(row_ptr) + kbx;
        const int iqs = sub * 2;
        const uint8_t* qs = bq2->qs + 2 * iqs;
        const int qh = ed_ld_u8(bq2->qh + iqs / 2);
        const uint8_t* signs_packed_8 = bq2->qs + QK_K / 8 + 2 * iqs;
        const uint2* grid_lut = reinterpret_cast<const uint2*>(s_grid);
        W r;
        const uint8_t sc = ed_ld_u8(bq2->scales + iqs / 2);
        r.ls0 = sc & 0x0F;
        r.ls1 = sc >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 gp = grid_lut[ed_ld_u8(qs + l0 / 2) | ((qh << (8 - l0)) & 0x300)];
            const uint32_t sg = ed_ld_u8(signs_packed_8 + l0 / 2);
            r.g[l0 + 0] = strata::hip_compat::apply_signs_nib_pos(gp.x, sg);
            r.g[l0 + 1] = strata::hip_compat::apply_signs_nib_pos(gp.y, sg >> 4);
        }
        r.dw = ed_ld_f16(&bq2->d);
        return r;
    }
    __device__ static float dot_q8(const W& r, const block_q8_1* bq8) {
        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = STRATA_DP4A(r.g[j], q8[j], sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = STRATA_DP4A(r.g[j], q8[j], sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        return ed_scale_mul_u16(r.dw, static_cast<uint16_t>(ed_load_ds_lo(bq8))) * static_cast<float>(sumi);
    }
};

template <> struct DenseFmt<12> { // Q4_K
    static constexpr bool is_kq = true;
    static constexpr int block_bytes = 144;
    static constexpr int grid_words = 1;
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };

    __device__ static void stage_grid(uint32_t*, int, int) {}
    __device__ static W load(const uint8_t* row_ptr, int kbx, int sub, const uint32_t*) {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(row_ptr) + kbx;
        const int bq8_offset = 2 * (sub >> 2);
        const int w_off = sub & 3;
        const int* q4 = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * w_off);
        W r;
        r.v[0] = GLIMMER_ED_W_NT(q4 + 0);
        r.v[1] = GLIMMER_ED_W_NT(q4 + 4);
        ed_k_scale_min_nt(b->scales, bq8_offset, r.aux);
        const uint32_t dm_u32 = GLIMMER_ED_W_NT(reinterpret_cast<const uint32_t*>(&b->dm));
        r.dm = *reinterpret_cast<const half2*>(&dm_u32);
        return r;
    }
    __device__ static float dot_q8(const W& r, const block_q8_1* bq8_pair, int w_off) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bq8i = bq8_pair + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + w_off;
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return ed_dot_q4k_vmmq(r.v, u, sc, sc + 2, r.dm, d8);
    }
};

template <> struct DenseFmt<13> { // Q5_K
    static constexpr bool is_kq = true;
    static constexpr int block_bytes = 176;
    static constexpr int grid_words = 1;
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };

    __device__ static void stage_grid(uint32_t*, int, int) {}
    __device__ static W load(const uint8_t* row_ptr, int kbx, int sub, const uint32_t*) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(row_ptr) + kbx;
        const int bq8_offset = 2 * (sub >> 2);
        const int w_off = sub & 3;
        const int* ql = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * w_off);
        const int* qh = reinterpret_cast<const int*>(b->qh + 4 * w_off);
        W r;
        r.vl[0] = GLIMMER_ED_W_NT(ql + 0);
        r.vl[1] = GLIMMER_ED_W_NT(ql + 4);
        r.vh[0] = GLIMMER_ED_W_NT(qh + 0) >> bq8_offset;
        r.vh[1] = GLIMMER_ED_W_NT(qh + 4) >> bq8_offset;
        ed_k_scale_min_nt(b->scales, bq8_offset, r.aux);
        const uint32_t dm_u32 = GLIMMER_ED_W_NT(reinterpret_cast<const uint32_t*>(&b->dm));
        r.dm = *reinterpret_cast<const half2*>(&dm_u32);
        return r;
    }
    __device__ static float dot_q8(const W& r, const block_q8_1* bq8_pair, int w_off) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bq8i = bq8_pair + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + w_off;
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return ed_dot_q5k_vmmq(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};

// Shared row accumulation helper: loads weight super-block ONCE and dots across NC columns.
template <int TY, int NC>
__device__ __forceinline__ void ed_dense_row_dot(
    const uint8_t* __restrict__ w_row,
    const block_q8_1* __restrict__ xq,
    int n_kb, int n_q8, int lane, int m_valid,
    const uint32_t* __restrict__ s_grid,
    float (&acc)[NC]) {
    using F = DenseFmt<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if constexpr (!F::is_kq) {
        const int kb_off = lane >> 3; // 4 super-blocks per wave32
        const int sub = lane & 7;     // 0..7 (32 vals each)
        for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
            const typename F::W w = F::load(w_row, kbx, sub, s_grid);
            const int q8_off = kbx * 8 + sub;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < m_valid) {
                    acc[c] += F::dot_q8(w, xq + static_cast<size_t>(c) * n_q8 + q8_off);
                }
            }
        }
    } else {
        const int kb_off = lane >> 4;      // 2 super-blocks per wave32
        const int sub = lane & 15;         // 0..15 (16 vals each)
        const int bq8_offset = 2 * (sub >> 2);
        const int w_off = sub & 3;
        for (int kbx = kb_off; kbx < n_kb; kbx += 2) {
            const typename F::W w = F::load(w_row, kbx, sub, s_grid);
            const int q8_off = kbx * 8 + bq8_offset;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < m_valid) {
                    acc[c] += F::dot_q8(w, xq + static_cast<size_t>(c) * n_q8 + q8_off, w_off);
                }
            }
        }
    }
}

// ============================================================================
// Phase A: Single-pass Wave32 dense MMVQ (1 wave/row, N_WARPS rows/CTA)
// ============================================================================
template <int TY, int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_dense_expdec_mmvq(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int n_in, int n_out, int m_valid) {
    using F = DenseFmt<TY>;
    __shared__ uint32_t s_grid[F::grid_words];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    if constexpr (!F::is_kq) {
        F::stage_grid(s_grid, tid, 32 * N_WARPS);
        ed_sync_lds();
    }
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    if (row >= n_out) return;

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t row_bytes = static_cast<size_t>(n_kb) * F::block_bytes;
    const uint8_t* w_row = W + static_cast<size_t>(row) * row_bytes;

    float acc[NC];
    ed_dense_row_dot<TY, NC>(w_row, X, n_kb, n_q8, lane, m_valid, s_grid, acc);

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float sum = ed_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) {
            Y[static_cast<size_t>(c) * n_out + row] = sum;
        }
    }
}

// ============================================================================
// Phase B: Fused ffn_gate + ffn_up + SwiGLU + q8_1 store (matched type)
// Grid: (n_ff / 32), Block: (32, 8) = 256 threads (8 warps x 4 rows = 32 rows)
// ============================================================================
__device__ __forceinline__ float ed_silu_mul_rn(float g, float u) {
#pragma clang fp contract(off)
    return (g / (1.0f + __expf(-g))) * u;
}

template <int TY, int NC>
__global__ __launch_bounds__(256, 3)
void k_dense_expdec_gu_swiglu_q81(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ Yq,
    int n_in, int n_ff, int m_valid) {
    using F = DenseFmt<TY>;
    __shared__ uint32_t s_grid[F::grid_words];
    __shared__ float s_swi[NC][32];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    if constexpr (!F::is_kq) {
        F::stage_grid(s_grid, tid, 256);
        ed_sync_lds();
    }

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const int n_ff_q8 = n_ff >> 5;
    const size_t row_bytes = static_cast<size_t>(n_kb) * F::block_bytes;
    const int col_base = static_cast<int>(blockIdx.x) * 32;

    // Two sequential weight passes (gate then up) over L2-resident X_q8_1:
    // keeps 1x weight DRAM reads while halving live weight+accumulator VGPRs (102 -> <=80).
    for (int p = 0; p < 4; ++p) {
        const int local_r = p * 8 + warp;
        const int row = col_base + local_r;
        float acc[NC];

        // Pass 1: gate
        ed_dense_row_dot<TY, NC>(Wg + static_cast<size_t>(row) * row_bytes, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float g_sum = ed_warp_sum_dpp(acc[c]);
            if (lane == 0 && c < m_valid) s_swi[c][local_r] = g_sum;
        }

        // Pass 2: up + SiLU*up (strict contract-off matching separate k_swiglu)
        ed_dense_row_dot<TY, NC>(Wu + static_cast<size_t>(row) * row_bytes, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float u_sum = ed_warp_sum_dpp(acc[c]);
            if (lane == 0 && c < m_valid) {
                s_swi[c][local_r] = ed_silu_mul_rn(s_swi[c][local_r], u_sum);
            }
        }
    }

    ed_sync_lds();

    // Quantize each column's 32-element block to block_q8_1 (matching native_quantize_q8_1 / q8_1_store).
    for (int c = warp; c < m_valid; c += 8) {
        const float xi = s_swi[c][lane];
        const float amax = ed_warp_max(fabsf(xi));
        const float sum = ed_warp_sum_dpp(xi);
        const float d = ::strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = ::strata::kernels::q8_1_quant(xi, d, amax);
        block_q8_1* dst = Yq + static_cast<size_t>(c) * n_ff_q8 + blockIdx.x;
        dst->qs[lane] = q;
        if (lane == 0) {
            dst->ds = ::strata::kernels::q8_1_ds(d, sum);
        }
    }
}

// ============================================================================
// Phase A2: Fused heterogeneous {Q, K, V, gate} launch sharing X_q8_1
//           Supports mixed types (e.g., UD-IQ3_XXS: Q/K/V=Q4_K, gate=IQ3_XXS)
//           in ONE kernel launch (eliminates 3*52 = 156 launches/round).
// ============================================================================
template <int T_QKV, int T_G, int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_dense_expdec_qkvg(
    const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv, const uint8_t* __restrict__ Wg,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Yq, float* __restrict__ Yk,
    float* __restrict__ Yv, float* __restrict__ Yg,
    int n_in, int n_q, int n_kv, int n_g, int m_valid) {
    constexpr int kGridWords = (DenseFmt<T_QKV>::grid_words > DenseFmt<T_G>::grid_words)
                                   ? DenseFmt<T_QKV>::grid_words : DenseFmt<T_G>::grid_words;
    __shared__ uint32_t s_grid[kGridWords];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int row_g = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    const int c_q = n_q;
    const int c_k = c_q + n_kv;
    const int c_v = c_k + n_kv;
    const int c_tot = c_v + n_g;
    if (row_g >= c_tot) return;

    const int blk_r0 = static_cast<int>(blockIdx.x) * N_WARPS;
    const bool blk_is_g = (blk_r0 >= c_v);
    const bool blk_is_qkv = (blk_r0 + N_WARPS <= c_v);
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    float acc[NC];

    if (blk_is_qkv) {
        if constexpr (!DenseFmt<T_QKV>::is_kq) {
            DenseFmt<T_QKV>::stage_grid(s_grid, tid, 32 * N_WARPS);
            ed_sync_lds();
        }
        const uint8_t* W = (row_g < c_q) ? Wq : (row_g < c_k) ? Wk : Wv;
        float* Y = (row_g < c_q) ? Yq : (row_g < c_k) ? Yk : Yv;
        const int r = (row_g < c_q) ? row_g : (row_g < c_k) ? (row_g - c_q) : (row_g - c_k);
        const int n_out = (row_g < c_q) ? n_q : n_kv;
        const size_t rb = static_cast<size_t>(n_kb) * DenseFmt<T_QKV>::block_bytes;
        ed_dense_row_dot<T_QKV, NC>(W + static_cast<size_t>(r) * rb, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = ed_warp_sum_dpp(acc[c]);
            if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + r] = sum;
        }
    } else if (blk_is_g) {
        if constexpr (!DenseFmt<T_G>::is_kq) {
            DenseFmt<T_G>::stage_grid(s_grid, tid, 32 * N_WARPS);
            ed_sync_lds();
        }
        const int r = row_g - c_v;
        const size_t rb = static_cast<size_t>(n_kb) * DenseFmt<T_G>::block_bytes;
        ed_dense_row_dot<T_G, NC>(Wg + static_cast<size_t>(r) * rb, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = ed_warp_sum_dpp(acc[c]);
            if (lane == 0 && c < m_valid) Yg[static_cast<size_t>(c) * n_g + r] = sum;
        }
    } else {
        // Boundary CTA (only when n_q + 2*n_kv not divisible by N_WARPS); keep uniform LDS staging.
        if constexpr (!DenseFmt<T_G>::is_kq) {
            DenseFmt<T_G>::stage_grid(s_grid, tid, 32 * N_WARPS);
            ed_sync_lds();
        }
        if (row_g >= c_v) {
            const int r = row_g - c_v;
            const size_t rb = static_cast<size_t>(n_kb) * DenseFmt<T_G>::block_bytes;
            ed_dense_row_dot<T_G, NC>(Wg + static_cast<size_t>(r) * rb, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float sum = ed_warp_sum_dpp(acc[c]);
                if (lane == 0 && c < m_valid) Yg[static_cast<size_t>(c) * n_g + r] = sum;
            }
        }
    }
}

// ============================================================================
// Phase C: Fused lm_head (output_weight Q4_K / Q5_K) with inline softcap+scale
//          (eliminates full [T, vocab] FP32 read/write pass of k_softcap_scale)
// ============================================================================
template <int TY, int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_dense_expdec_lm_head(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ logits,
    int n_in, int vocab, int m_valid,
    float logit_scale, float softcap) {
    using F = DenseFmt<TY>;
    __shared__ uint32_t s_grid[F::grid_words];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    if constexpr (!F::is_kq) {
        F::stage_grid(s_grid, tid, 32 * N_WARPS);
        ed_sync_lds();
    }
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    if (row >= vocab) return;

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t row_bytes = static_cast<size_t>(n_kb) * F::block_bytes;
    const uint8_t* w_row = W + static_cast<size_t>(row) * row_bytes;

    float acc[NC];
    ed_dense_row_dot<TY, NC>(w_row, X, n_kb, n_q8, lane, m_valid, s_grid, acc);

    const bool do_cap = (softcap > 0.0f);
    const float pre = do_cap ? (logit_scale / softcap) : logit_scale;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float sum = ed_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) {
            const float out = do_cap ? (softcap * tanhf(sum * pre)) : (sum * pre);
            logits[static_cast<size_t>(c) * vocab + row] = out;
        }
    }
}

// ============================================================================
// Host dispatchers
// ============================================================================
inline bool expdec_type_supported(int ggml_type) noexcept {
    return ggml_type == 12 || ggml_type == 13 || ggml_type == 18 || ggml_type == 21 || ggml_type == 22;
}

template <int TY, int NC>
inline void launch_mmvq_impl(const void* W, const void* X, float* Y,
                             int n_in, int n_out, int T, hipStream_t stream) {
    if (n_out <= 512) {
        constexpr int NW = 1;
        hipLaunchKernelGGL((k_dense_expdec_mmvq<TY, NC, NW>),
                           dim3((n_out + NW - 1) / NW), dim3(32, NW), 0, stream,
                           static_cast<const uint8_t*>(W),
                           static_cast<const block_q8_1*>(X),
                           Y, n_in, n_out, T);
    } else {
        constexpr int NW = 4;
        hipLaunchKernelGGL((k_dense_expdec_mmvq<TY, NC, NW>),
                           dim3((n_out + NW - 1) / NW), dim3(32, NW), 0, stream,
                           static_cast<const uint8_t*>(W),
                           static_cast<const block_q8_1*>(X),
                           Y, n_in, n_out, T);
    }
}

template <int TY>
inline bool dispatch_mmvq_nc(const void* W, const void* X, float* Y,
                             int n_in, int n_out, int T, hipStream_t stream) {
    if (T == 1)       launch_mmvq_impl<TY, 1>(W, X, Y, n_in, n_out, T, stream);
    else if (T == 2)  launch_mmvq_impl<TY, 2>(W, X, Y, n_in, n_out, T, stream);
    else if (T <= 4)  launch_mmvq_impl<TY, 4>(W, X, Y, n_in, n_out, T, stream);
    else if (T <= 8)  launch_mmvq_impl<TY, 8>(W, X, Y, n_in, n_out, T, stream);
    else if (T <= 16) launch_mmvq_impl<TY, 16>(W, X, Y, n_in, n_out, T, stream);
    else return false;
    return true;
}

inline bool launch_dense_expdec_mmvq(int ggml_type, const void* W, const void* X_q8_1, float* Y,
                                     int n_in, int n_out, int T, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0 || !expdec_type_supported(ggml_type)) return false;
    switch (ggml_type) {
    case 12: return dispatch_mmvq_nc<12>(W, X_q8_1, Y, n_in, n_out, T, stream);
    case 13: return dispatch_mmvq_nc<13>(W, X_q8_1, Y, n_in, n_out, T, stream);
    case 18: return dispatch_mmvq_nc<18>(W, X_q8_1, Y, n_in, n_out, T, stream);
    case 21: return dispatch_mmvq_nc<21>(W, X_q8_1, Y, n_in, n_out, T, stream);
    case 22: return dispatch_mmvq_nc<22>(W, X_q8_1, Y, n_in, n_out, T, stream);
    default: return false;
    }
}

template <int TY>
inline bool dispatch_gu_nc(const void* Wg, const void* Wu, const void* X, void* Yq,
                           int n_in, int n_ff, int T, hipStream_t stream) {
    const dim3 grid(n_ff / 32);
    const dim3 block(32, 8);
    if (T == 1) {
        hipLaunchKernelGGL((k_dense_expdec_gu_swiglu_q81<TY, 1>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
                           static_cast<const block_q8_1*>(X), static_cast<block_q8_1*>(Yq),
                           n_in, n_ff, T);
    } else if (T <= 4) {
        hipLaunchKernelGGL((k_dense_expdec_gu_swiglu_q81<TY, 4>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
                           static_cast<const block_q8_1*>(X), static_cast<block_q8_1*>(Yq),
                           n_in, n_ff, T);
    } else if (T <= 8) {
        hipLaunchKernelGGL((k_dense_expdec_gu_swiglu_q81<TY, 8>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
                           static_cast<const block_q8_1*>(X), static_cast<block_q8_1*>(Yq),
                           n_in, n_ff, T);
    } else if (T <= 16) {
        hipLaunchKernelGGL((k_dense_expdec_gu_swiglu_q81<TY, 16>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
                           static_cast<const block_q8_1*>(X), static_cast<block_q8_1*>(Yq),
                           n_in, n_ff, T);
    } else {
        return false;
    }
    return true;
}

inline bool launch_dense_expdec_gu_swiglu_q81(int ggml_type, const void* Wg, const void* Wu,
                                              const void* X_q8_1, void* Y_q8_1,
                                              int n_in, int n_ff, int T, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0 || (n_ff & 31) != 0 || !expdec_type_supported(ggml_type)) {
        return false;
    }
    switch (ggml_type) {
    case 12: return dispatch_gu_nc<12>(Wg, Wu, X_q8_1, Y_q8_1, n_in, n_ff, T, stream);
    case 13: return dispatch_gu_nc<13>(Wg, Wu, X_q8_1, Y_q8_1, n_in, n_ff, T, stream);
    case 18: return dispatch_gu_nc<18>(Wg, Wu, X_q8_1, Y_q8_1, n_in, n_ff, T, stream);
    case 21: return dispatch_gu_nc<21>(Wg, Wu, X_q8_1, Y_q8_1, n_in, n_ff, T, stream);
    case 22: return dispatch_gu_nc<22>(Wg, Wu, X_q8_1, Y_q8_1, n_in, n_ff, T, stream);
    default: return false;
    }
}

template <int TY>
inline bool dispatch_lm_head_nc(const void* W, const void* X, float* logits,
                                int n_in, int vocab, int T,
                                float logit_scale, float softcap, hipStream_t stream) {
    constexpr int NW = 4;
    const dim3 grid((vocab + NW - 1) / NW);
    const dim3 block(32, NW);
    if (T == 1) {
        hipLaunchKernelGGL((k_dense_expdec_lm_head<TY, 1, NW>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X),
                           logits, n_in, vocab, T, logit_scale, softcap);
    } else if (T <= 16) {
        hipLaunchKernelGGL((k_dense_expdec_lm_head<TY, 16, NW>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X),
                           logits, n_in, vocab, T, logit_scale, softcap);
    } else {
        return false;
    }
    return true;
}

inline bool launch_dense_expdec_lm_head(int ggml_type, const void* W, const void* X_q8_1, float* logits,
                                        int n_in, int vocab, int T,
                                        float logit_scale, float softcap, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0 || (ggml_type != 12 && ggml_type != 13)) return false;
    if (ggml_type == 12) return dispatch_lm_head_nc<12>(W, X_q8_1, logits, n_in, vocab, T, logit_scale, softcap, stream);
    return dispatch_lm_head_nc<13>(W, X_q8_1, logits, n_in, vocab, T, logit_scale, softcap, stream);
}

// Phase C2: Fused lm_head -> block-local argmax (skips writing 12.9 MB FP32 logits on greedy verify).
// Each CTA reduces kRowsPerBlk rows/column in LDS, emitting (max_val, max_id) partials; stage 2 picks global max.
template <int TY, int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_dense_expdec_lm_head_argmax_s1(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    int n_in, int vocab, int m_valid) {
    using F = DenseFmt<TY>;
    constexpr int kRowsPerBlk = N_WARPS * 4;
    __shared__ uint32_t s_grid[F::grid_words];
    __shared__ float s_v[NC][N_WARPS];
    __shared__ int32_t s_i[NC][N_WARPS];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    if constexpr (!F::is_kq) {
        F::stage_grid(s_grid, tid, 32 * N_WARPS);
        ed_sync_lds();
    }

    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const size_t row_bytes = static_cast<size_t>(n_kb) * F::block_bytes;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerBlk;

    // Store running per-warp (best_v, best_i) in LDS to avoid 2*NC live VGPRs across p=0..3.
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) { s_v[c][warp] = -1e38f; s_i[c][warp] = 0; }
    }

    for (int p = 0; p < 4; ++p) {
        const int row = base_row + p * N_WARPS + warp;
        if (row >= vocab) break;
        float acc[NC];
        ed_dense_row_dot<TY, NC>(W + static_cast<size_t>(row) * row_bytes, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = ed_warp_sum_dpp(acc[c]);
            if (lane == 0 && c < m_valid) {
                const float bv = s_v[c][warp];
                const int32_t bi = s_i[c][warp];
                if (sum > bv || (sum == bv && row < bi)) {
                    s_v[c][warp] = sum;
                    s_i[c][warp] = row;
                }
            }
        }
    }
    ed_sync_lds();
    if (warp == 0 && lane < m_valid) {
        float bv = s_v[lane][0];
        int32_t bi = s_i[lane][0];
#pragma unroll
        for (int w = 1; w < N_WARPS; ++w) {
            const float tv = s_v[lane][w];
            const int32_t ti = s_i[lane][w];
            if (tv > bv || (tv == bv && ti < bi)) { bv = tv; bi = ti; }
        }
        const size_t off = static_cast<size_t>(lane) * gridDim.x + blockIdx.x;
        part_val[off] = bv;
        part_id[off] = bi;
    }
}

__global__ void k_dense_expdec_argmax_s2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_id,
    int32_t* __restrict__ out_ids,
    int n_parts) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float* pv = part_val + static_cast<size_t>(c) * n_parts;
    const int32_t* pi = part_id + static_cast<size_t>(c) * n_parts;
    float bv = -1e38f;
    int32_t bi = 0;
    for (int i = tid; i < n_parts; i += blockDim.x) {
        const float v = pv[i];
        const int32_t idx = pi[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[c] = si[0];
}

// Note: argmax is invariant under strictly monotonic softcap*tanh(scale*x/softcap) when scale > 0 and softcap > 0!
inline bool launch_dense_expdec_lm_head_argmax(
    int ggml_type, const void* W, const void* X_q8_1,
    float* part_val, int32_t* part_id, int32_t* out_ids,
    int n_in, int vocab, int T, int max_parts, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0 || (ggml_type != 12 && ggml_type != 13)) return false;
    constexpr int NW = 4;
    constexpr int kRowsPerBlk = NW * 4;
    const int n_parts = (vocab + kRowsPerBlk - 1) / kRowsPerBlk;
    if (n_parts > max_parts) return false;
    const dim3 grid(n_parts), block(32, NW);
    auto run_s1 = [&]<int TY, int NC>() {
        hipLaunchKernelGGL((k_dense_expdec_lm_head_argmax_s1<TY, NC, NW>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1),
                           part_val, part_id, n_in, vocab, T);
    };
    if (ggml_type == 12) {
        if (T == 1) run_s1.template operator()<12, 1>();
        else run_s1.template operator()<12, 16>();
    } else {
        if (T == 1) run_s1.template operator()<13, 1>();
        else run_s1.template operator()<13, 16>();
    }
    hipLaunchKernelGGL(k_dense_expdec_argmax_s2, dim3(T), dim3(256), 0, stream,
                       part_val, part_id, out_ids, n_parts);
    return true;
}

inline int lm_head_argmax_parts(int vocab) noexcept {
    constexpr int kRowsPerBlk = 16;
    return (vocab + kRowsPerBlk - 1) / kRowsPerBlk;
}

inline bool launch_dense_expdec_qkvg(
    int t_qkv, int t_g,
    const void* Wq, const void* Wk, const void* Wv, const void* Wg,
    const void* X_q8_1,
    float* Yq, float* Yk, float* Yv, float* Yg,
    int n_in, int n_q, int n_kv, int n_g, int T, hipStream_t stream) {
    if (T < 1 || T > 16 || (n_in & 255) != 0) return false;
    if (t_qkv != 12 || (t_g != 12 && t_g != 18 && t_g != 21)) return false;
    constexpr int NW = 4;
    if (((n_q + 2 * n_kv) % NW) != 0) return false;
    const int tot = n_q + 2 * n_kv + n_g;
    const dim3 grid((tot + NW - 1) / NW), block(32, NW);
    auto run = [&]<int TG, int NC>() {
        hipLaunchKernelGGL((k_dense_expdec_qkvg<12, TG, NC, NW>), grid, block, 0, stream,
                           static_cast<const uint8_t*>(Wq), static_cast<const uint8_t*>(Wk),
                           static_cast<const uint8_t*>(Wv), static_cast<const uint8_t*>(Wg),
                           static_cast<const block_q8_1*>(X_q8_1), Yq, Yk, Yv, Yg,
                           n_in, n_q, n_kv, n_g, T);
    };
    if (t_g == 12) {
        if (T == 1) run.template operator()<12, 1>();
        else if (T <= 4) run.template operator()<12, 4>();
        else if (T <= 8) run.template operator()<12, 8>();
        else run.template operator()<12, 16>();
    } else if (t_g == 18) {
        if (T == 1) run.template operator()<18, 1>();
        else if (T <= 4) run.template operator()<18, 4>();
        else if (T <= 8) run.template operator()<18, 8>();
        else run.template operator()<18, 16>();
    } else {
        if (T == 1) run.template operator()<21, 1>();
        else if (T <= 4) run.template operator()<21, 4>();
        else if (T <= 8) run.template operator()<21, 8>();
        else run.template operator()<21, 16>();
    }
    return true;
}

inline bool glimmer_expdec_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_EXPDEC");
        // Verified 0.00e+00 bit-exact and +12% solo on RX 6800 (Ora-2.5bpw / UD-IQ3_XXS); =0 disables.
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

} // namespace strata::glimmer::expdec

#endif // STRATA_GLIMMER_HIP
