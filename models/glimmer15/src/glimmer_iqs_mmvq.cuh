#pragma once
// engine/src/glimmer15/glimmer_iqs_mmvq.cuh
// Native Wave32 RDNA2 (gfx1030/1031/1032) dense MMVQ for GGML type 22 (IQ2_S) and type 21 (IQ3_S): the FFN gate/up
// tensors of the Muse-Glimmer 1.5 hybrid (PLAN.md 4z): 16 IQ2_S + 88 IQ3_S matrices, 42-57 MB each, ~5.7 GB - the
// biggest share of the DFlash-2 verify round.  At T <= 16 they run today through strata::kernels::iq_mmvq ->
// mmvq_multi_kernel (iq_kernels.cu; STRATA_GLIMMER_EXPDEC=1 would take 21/22 via the EXPDEC block and is opt-in):
//
//   IQ2_S: Split<22> = SplitLs2::apply - per 32 weights per lane 2+2+1+1 narrow NT weight loads (grid bytes, sign
//   bytes, qh, scales; the 82-B super-block only aligns things to 2 B), 4 DEPENDENT 8-B grid lookups from GLOBAL
//   memory (iq2s_grid, 8 KB; LDS staging there is opt-in via STRATA_IQ_STAGE_GRID_MMVQ, off), 8 dp4a, the two-scale
//   integer step, fdot2, fmac - the decode-latency-bound shape the IQ2_XXS port measured at ~150 GB/s for this family
//   (rocprof: 28.4 ms IQ2_S + 7.2 ms IQ3_S + 2.6 ms IQ3_XXS per forward at T=16, ~276 us per call).
//
// This file is the IQ2_XXS kernel's treatment (glimmer_iq2xxs.cuh, Q-glimmer-iq2xxs-path.md) for the two formats:
// the glimmer row/tile convention - one wave per output row, N_WARPS rows per block, 4 super-blocks per wave step
// (kb_off = lane >> 3), one 32-weight sub-block per lane (sub = lane & 7), sdot4 against the engine's q8_1, DPP
// row_xmask sum.  That is also mmvq_multi_kernel's own mapping (k = lane + 32j, ipb = 8, step = 2  =>  kbx =
// (lane>>3) + 4j, iqs = 2*(lane&7)), and the per-sub-block arithmetic below is Split<22>/Split<21>::apply verbatim,
// so the per-lane fp32 chain and the xor-16/8/4/2/1 tree are the SAME sums in the SAME order  =>  bitwise equal to
// today's path for every T <= 16 (the shipped code object contracts `s += d * sumi` into v_fmac_f32; fmaf here is
// that contraction - the scheme gate-proven bitwise on silicon for IQ2_XXS).  What changes is only how the bytes
// reach the VALU:
//
//   * IQ2_S: one 4-B load for the sub-block's four 8-bit grid indices (qs[4s..4s+3]), one 4-B load for its four
//     sign bytes (qs[32+4s..]), one byte each for qh[s]/scales[s], the fp16 d - 5 independent loads, no dependent
//     index->table chain through L1.  The 10-bit index = qs byte | ((qh << (8-2l)) & 0x300); the sign byte is used
//     raw (no 7-bit + parity unpacking: that is the format's point).  Both dwords sit at 2 mod 4 for odd
//     super-blocks; LLVM's AMDGPU target lowers the misaligned global dword load to one global_load_dword
//     (allowsMisalignedMemoryAccesses - the shipped kernel and the IQ2_XXS kernel already issue 2-mod-4 loads).
//   * IQ3_S: one 8-B load for the sub-block's four 16-bit pairs (qs[8s..8s+7], the shipped HIPCC branch memcpy's
//     the same 8 B), one 4-B load for signs[4s..4s+3], qh[s]/scales[s/2] bytes, d - 5 independent loads; 8 lookups
//     into iq3s_grid (2 KB) with the qh bit selecting entry bit 8.
//   * the codebooks staged into LDS once per block (IQ2_S: 8 KB - 1024 x 8 B; IQ3_S: 2 KB - 512 x 4 B), one
//     LDS-only barrier, lookups are ds_read_b64 / ds_read_b32; no global round trip competing with the weight stream.
//   * the same 4-buffer static prefetch as glimmer_iq2xxs.cuh: the loop is an explicit 4-step group (16
//     super-blocks) over 4 static buffers, the load for step k + 12 issued at the start of step k into the buffer
//     step k - 4 vacated.  Non-temporal (glc slc) like every glimmer weight stream, so the q8_1 activation stays
//     L1-resident.
//   * the reference integer arithmetic unchanged: IQ2_S sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0+sumi1)/2)/4 with
//     ls = the two 4-bit scales (sumi0 = weights 0..15, sumi1 = weights 16..31, dp4a chains in j order); IQ3_S
//     sumi *= 1 + 2*((scales[sub/2] >> (4*(sub&1))) & 0xF).  d = f32(dw) * f32(dx) exactly via v_dot2c_f32_f16,
//     acc = fma(d, sumi, acc).  The sign negate m = b * 0xFF is one v_perm_b32 over a {0x00, 0xFF} pair; both
//     codebooks have no zero bytes (iq2s_grid: {8, 25, 43}; iq3s_grid: odd 1..15), so the +b negate never carries
//     across byte lanes.
//
// Integration (documented, not applied - glimmer_engine.cu is not mine): route ggml types 21 (IQ3_S) and 22
// (IQ2_S) at T = 1..16 to launch_iq3s_mmvq / launch_iq2s_mmvq before the EXPDEC block, behind GLIMMER_IQS_OFF=1 -
// see docs/dev-log/attend-plan/T-glimmer-iqs-mmvq.md.  Type 23 here is IQ4_XS (glimmer_model.hpp:151), not IQ2_S;
// it is untouched.
//
// Resources (gfx1030 code object of the test): see the audit table in
// docs/dev-log/attend-plan/T-glimmer-iqs-mmvq.md.  0-GPU verified (compile + VGPR/SGPR/spill + objdump); the run
// gates are in tests/hip/glimmer_iqs_mmvq_test.cpp.

#include "glimmer_hip_compat.cuh"

#if defined(STRATA_GLIMMER_HIP)

#include "strata/kernels/dp4a.hpp"
#include "strata/hip_compat/intrinsics.hpp"
#include <hip/hip_fp16.h>
#include <cstdint>

// The block structs and the grid tables, as every IQ kernel in the tree gets them (safe alongside
// glimmer_iq2xxs.cuh: strata-quant-common.h is guarded by GGML_COMMON_DECL/IMPL).
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

// #778: `__shared__ alignas(16)` does not compile for gfx1030 (HIP); the attribute after the declarator does.
// Distinct name from glimmer_iq2xxs.cuh's macro: both headers may be included in one translation unit.
#ifndef GLIMMER_IQS_SHARED_ALIGN16
#define GLIMMER_IQS_SHARED_ALIGN16(T, name, ...) __shared__ T name[__VA_ARGS__] __attribute__((aligned(16)))
#endif

#ifndef GLIMMER_IQS_NT
#if defined(__HIPCC__) && !defined(STRATA_NO_NT_WEIGHTS)
#define GLIMMER_IQS_NT(p) __builtin_nontemporal_load(p)
#else
#define GLIMMER_IQS_NT(p) (*(p))
#endif
#endif

namespace strata::glimmer::iqs {

static_assert(sizeof(block_iq2_s) == 82, "IQ2_S super-block: fp16 d + 64 B qs (32 grid + 32 sign) + 8 qh + 8 scales = 82 B for 256 weights");
static_assert(sizeof(block_iq3_s) == 110, "IQ3_S super-block: fp16 d + 64 qs + 8 qh + 32 signs + 4 scales = 110 B for 256 weights");
static_assert(sizeof(block_q8_1) == 36, "q8_1 block: half2 ds + 32 x int8 = 36 B");

constexpr int kQk        = 256;   // weights per super-block
constexpr int kIq2sBytes = 82;    // block_iq2_s stride
constexpr int kIq3sBytes = 110;   // block_iq3_s stride
constexpr int kIq2sGridWords = 2048;  // iq2s_grid: 1024 entries x 8 B = 8 KB = 2048 words (LDS, uint32)
constexpr int kIq3sGridWords = 512;   // iq3s_grid: 512 entries x 4 B = 2 KB = 512 words
constexpr int kMaxNC     = 16;    // T = 1..16 accepted: the engine's decode + DFlash-2 verify window.  NC templates
                                  // are 1/2/4/8 only: T 9..16 runs as two 8-column chunk launches (the engine's own
                                  // chunked structure at T > 8 today; a single NC = 16 pass needs 66-70 VGPR)

// Offsets into one super-block (bytes), block layout (strata-quant-common.h):
//   IQ2_S: d@0 u16 | qs@2: grid[32] + signs[32] | qh@66 | scales@74
//   IQ3_S: d@0 u16 | qs@2 | qh@66 | signs@74 | scales@106
constexpr int kIq2sGridOff = 2, kIq2sSignOff = 34, kIq2sQhOff = 66, kIq2sScOff = 74;
constexpr int kIq3sQsOff = 2, kIq3sQhOff = 66, kIq3sSignOff = 74, kIq3sScOff = 106;

__device__ __forceinline__ void iqs_sync_lds() {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");   // #3259: the staging barrier only needs LDS visibility
#else
    __syncthreads();
#endif
}

// xor-16 (ds_bpermute) + row_xmask 8/4/2/1: the same addition tree as mmvq_multi_kernel's warp_sum (s26ts::tplain<16>)
// and as glimmer_iq2xxs.cuh's iq2_warp_sum_dpp (fp add commutes bitwise, so x + y == y + x at every level).
__device__ __forceinline__ float iqs_warp_sum_dpp(float v) {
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

// The 8 B of one 32-weight sub-block's index bytes: byte i negated where sign bit i is set; the codebook bytes are
// >= 1, so (g ^ 0xFF) + 1 = 256 - g never carries into the next byte.  m = b * 0xFF with b's bytes in {0, 1} is one
// v_perm_b32 over a {0x00, 0xFF} pair - the form of glimmer_iq2xxs.cuh's iq2_sign_negate4 (upstream #9510's
// iq_sign_negate4; LLVM folds (b << 8) - b back into b * 255 = the shipped kernel's quarter-rate v_mul_lo_u32).
__device__ __forceinline__ int iqs_sign_negate4(uint32_t grid, uint32_t nib) {
    const uint32_t b = __umul24(nib & 0xFu, 0x204081u) & 0x01010101u;     // sign bit i -> byte i (0 or 1)
    const uint32_t m = __builtin_amdgcn_perm(0u, 0x0000FF00u, b);          // v_perm_b32: 0x00, or 0xFF where b = 1
    return static_cast<int>((grid ^ m) + b);
}

// Codebook staging: 8 B a thread (one dwordx2 + one ds_write_b64; fewer threads loop).  A plain (cached) load:
// every block of the grid reads the same table, so it is an L1/L2/Infinity-Cache hit after the first.
__device__ __forceinline__ void iqs_stage_grid(const void* __restrict__ src_table, uint32_t* __restrict__ s_grid,
                                               int grid_u2, int tid, int nthreads) {
    const uint2* src = reinterpret_cast<const uint2*>(src_table);
    uint2* dst = reinterpret_cast<uint2*>(s_grid);
#pragma unroll
    for (int i = tid; i < grid_u2; i += nthreads) dst[i] = src[i];
}

// ---------------------------------------------------------------- IQ2_S (GGML 22)
// The 10 B of one 32-weight sub-block: 4 grid indices (8 weights each), 4 sign bytes, this sub-block's qh byte, its
// scale byte, and the super-block's fp16 d (raw bits).  qh|sc|d pack into one register (3 per buffer, the prefetch
// stays 12 VGPR); the unpack is 3 byte extracts at use time.
struct __attribute__((aligned(8))) Iq2sSubWords { uint32_t grid4, sign4, qhscd; };

// The dwords sit at 2 mod 4 for odd super-blocks (82-B stride); see the header for the alignment argument.
__device__ __forceinline__ Iq2sSubWords iq2s_load_sub(const block_iq2_s* __restrict__ bq, int sub) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(bq);
    Iq2sSubWords r;
    r.grid4 = GLIMMER_IQS_NT(reinterpret_cast<const uint32_t*>(p + kIq2sGridOff + 4 * sub));
    r.sign4 = GLIMMER_IQS_NT(reinterpret_cast<const uint32_t*>(p + kIq2sSignOff + 4 * sub));
    const uint32_t qh = GLIMMER_IQS_NT(p + kIq2sQhOff + sub);
    const uint32_t sc = GLIMMER_IQS_NT(p + kIq2sScOff + sub);
    const uint32_t d  = GLIMMER_IQS_NT(reinterpret_cast<const uint16_t*>(p));
    r.qhscd = qh | (sc << 8) | (d << 16);
    return r;
}

// Split<22>::load (iq_kernels.cu) on an LDS codebook: idx = qs byte | ((qh << (8-2l)) & 0x300), the sign byte raw;
// g[2l] holds weights 8l..8l+3 (grid word low half), g[2l+1] weights 8l+4..8l+7.  ls0/ls1 = the sub-block's two
// 4-bit scales (weights 0..15 / 16..31).
struct Iq2sSubBlock { int g[8]; int ls0, ls1; };

__device__ __forceinline__ Iq2sSubBlock iq2s_decode_sub(const Iq2sSubWords& w, const uint2* __restrict__ grid_lut) {
    Iq2sSubBlock r;
    const uint32_t qh = w.qhscd & 0xFFu;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((w.grid4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 gp = grid_lut[idx];                                    // ds_read_b64
        const uint32_t sg = (w.sign4 >> (8 * l)) & 0xFFu;
        r.g[2 * l + 0] = iqs_sign_negate4(gp.x, sg);
        r.g[2 * l + 1] = iqs_sign_negate4(gp.y, sg >> 4);
    }
    r.ls0 = static_cast<int>((w.qhscd >> 8) & 0x0Fu);
    r.ls1 = static_cast<int>((w.qhscd >> 12) & 0x0Fu);
    return r;
}

// SplitLs2::apply's arithmetic against one q8_1 block, accumulated: sumi0 = weights 0..15 (dp4a j = 0..3 in order),
// sumi1 = weights 16..31 (j = 4..7), then the reference's integer expression; the rest is exactly the reference's
// operations in the reference's order, with the shipped kernel's fma contraction of `acc += d * sumi`.
__device__ __forceinline__ float iq2s_dot_q8_acc(const Iq2sSubBlock& w, const block_q8_1* __restrict__ bq8,
                                                 uint32_t qhscd, float acc) {
    const int* u = reinterpret_cast<const int*>(bq8->qs);
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) sumi0 = STRATA_DP4A(w.g[j], u[j], sumi0);         // v_dot4c_i32_i8: |sumi0| < 2^18
#pragma unroll
    for (int j = 4; j < 8; ++j) sumi1 = STRATA_DP4A(w.g[j], u[j], sumi1);
    const int sumi = (sumi0 * w.ls0 + sumi1 * w.ls1 + (sumi0 + sumi1) / 2) / 4;   // the reference's exact integers
    const float d = strata_scale_mul_f16(__ushort_as_half(static_cast<unsigned short>(qhscd >> 16)), bq8->ds);   // v_dot2c_f32_f16: exact
    return fmaf(d, static_cast<float>(sumi), acc);                                // v_fmac_f32 - the shipped contraction
}

// ---------------------------------------------------------------- IQ3_S (GGML 21)
// The 13 B of one 32-weight sub-block: 4 x 16-bit grid pairs, 4 sign bytes, this sub-block's qh byte, its scale
// nibble's byte, and the super-block's fp16 d.  qh|sc|d pack into one register (4 per buffer).
struct __attribute__((aligned(8))) Iq3sSubWords { uint32_t qs0, qs1, sign4, qhscd; };

__device__ __forceinline__ Iq3sSubWords iq3s_load_sub(const block_iq3_s* __restrict__ bq, int sub) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(bq);
    Iq3sSubWords r;
    const unsigned long long qs8 = GLIMMER_IQS_NT(reinterpret_cast<const unsigned long long*>(p + kIq3sQsOff + 8 * sub));
    r.qs0   = static_cast<uint32_t>(qs8);
    r.qs1   = static_cast<uint32_t>(qs8 >> 32);
    r.sign4 = GLIMMER_IQS_NT(reinterpret_cast<const uint32_t*>(p + kIq3sSignOff + 4 * sub));
    const uint32_t qh = GLIMMER_IQS_NT(p + kIq3sQhOff + sub);
    const uint32_t sc = GLIMMER_IQS_NT(p + kIq3sScOff + sub / 2);
    const uint32_t d  = GLIMMER_IQS_NT(reinterpret_cast<const uint16_t*>(p));
    r.qhscd = qh | (sc << 8) | (d << 16);
    return r;
}

// Split<21>::load's HIPCC branch on an LDS codebook: the 9-bit index = qs byte | bit 8 from qh (bit 2l of qh for the
// pair's low byte, bit 2l+1 for the high byte); the sign byte raw.  ls = 1 + 2 * the sub-block's 4-bit scale.
struct Iq3sSubBlock { int g[8]; int ls; };

__device__ __forceinline__ Iq3sSubBlock iq3s_decode_sub(const Iq3sSubWords& w, int sub, const uint32_t* __restrict__ grid_lut) {
    Iq3sSubBlock r;
    const uint32_t qh = w.qhscd & 0xFFu;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int l0 = 2 * p;
        const uint32_t qw = (p & 2) ? w.qs1 : w.qs0;                       // compile-time select, no code emitted
        const uint32_t qpair = (p & 1) ? (qw >> 16) : (qw & 0xFFFFu);
        const uint32_t g0 = grid_lut[(qpair & 0xFFu) | ((qh << (8 - l0)) & 0x100u)];   // ds_read_b32
        const uint32_t g1 = grid_lut[(qpair >> 8)   | ((qh << (7 - l0)) & 0x100u)];
        const uint32_t sg = (w.sign4 >> (8 * p)) & 0xFFu;
        r.g[l0 + 0] = iqs_sign_negate4(g0, sg);
        r.g[l0 + 1] = iqs_sign_negate4(g1, sg >> 4);
    }
    r.ls = 1 + 2 * (static_cast<int>((w.qhscd >> 8) >> ((sub & 1) << 2)) & 0x0F);  // = 1 + 2*((scales[sub/2] >> ((2*sub)<<1) & 4)) & 0xF)
    return r;
}

// Split<21>::apply's arithmetic, accumulated: the dot's integer part is order-free, the rest is exactly the
// reference's operations in the reference's order, with the shipped kernel's fma contraction.
__device__ __forceinline__ float iq3s_dot_q8_acc(const Iq3sSubBlock& w, const block_q8_1* __restrict__ bq8,
                                                 uint32_t qhscd, float acc) {
    const int* u = reinterpret_cast<const int*>(bq8->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(w.g[j], u[j], sumi);   // |sumi| <= 8 * 15 * 127 < 2^14
    sumi *= w.ls;                                                         // |sumi * ls| < 2^19, exact
    const float d = strata_scale_mul_f16(__ushort_as_half(static_cast<unsigned short>(qhscd >> 16)), bq8->ds);
    return fmaf(d, static_cast<float>(sumi), acc);
}

// One row against NC q8_1 activations (columns c < m_valid), the whole wave: lane (kb_off, sub) takes sub-block
// `sub` of super-blocks kb_off, kb_off + 4, ...; per lane the fp32 chain runs kbx ascending, as row_dot_multi's
// k = lane + 32j does (ipb = 8, step = 2).
//
// Weight stream: the glimmer_iq2xxs.cuh 4-step group (16 super-blocks per loop iteration) over 4 static buffers,
// the load for step k + 12 issued at the start of step k into the buffer step k - 4 vacated (unroll 4 makes the
// rotation static: no register copies for the scheduler to hoist a wait to).  A step's words are ~2 whole steps in
// flight before their first use; non-temporal, so the activation stays L1-resident.
template <int NC>
__device__ __forceinline__ void iq2s_row_dot(
    const uint8_t* __restrict__ w_row, const block_q8_1* __restrict__ xq,
    int n_kb, int n_q8, int lane, int m_valid, const uint2* __restrict__ grid_lut, float (&acc)[NC])
{
    const int kb_off = lane >> 3;                     // 4 super-blocks per wave step: 328 B
    const int sub    = lane & 7;                      // this lane's 32-weight sub-block
    const block_iq2_s* bw = reinterpret_cast<const block_iq2_s*>(w_row);

#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    Iq2sSubWords w[4] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {                     // steps kb_off, +4, +8; the 4th buffer is first filled by step 0's prefetch
        if (kb_off + 4 * j < n_kb) w[j] = iq2s_load_sub(bw + kb_off + 4 * j, sub);
    }
    for (int kbx = kb_off; kbx < n_kb; kbx += 16) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kbx + 4 * j;
            const int jp = (j + 3) & 3;               // the buffer of step k - 4 (consumed), refilled with step k + 12
            if (k + 12 < n_kb) w[jp] = iq2s_load_sub(bw + k + 12, sub);
            if (k < n_kb) {
                const size_t q8_off = static_cast<size_t>(k) * 8 + sub;
                const Iq2sSubBlock sb = iq2s_decode_sub(w[j], grid_lut);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < m_valid) acc[c] = iq2s_dot_q8_acc(sb, xq + static_cast<size_t>(c) * n_q8 + q8_off, w[j].qhscd, acc[c]);
                }
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void iq3s_row_dot(
    const uint8_t* __restrict__ w_row, const block_q8_1* __restrict__ xq,
    int n_kb, int n_q8, int lane, int m_valid, const uint32_t* __restrict__ grid_lut, float (&acc)[NC])
{
    const int kb_off = lane >> 3;                     // 4 super-blocks per wave step: 440 B
    const int sub    = lane & 7;
    const block_iq3_s* bw = reinterpret_cast<const block_iq3_s*>(w_row);

#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    Iq3sSubWords w[4] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (kb_off + 4 * j < n_kb) w[j] = iq3s_load_sub(bw + kb_off + 4 * j, sub);
    }
    for (int kbx = kb_off; kbx < n_kb; kbx += 16) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kbx + 4 * j;
            const int jp = (j + 3) & 3;
            if (k + 12 < n_kb) w[jp] = iq3s_load_sub(bw + k + 12, sub);
            if (k < n_kb) {
                const size_t q8_off = static_cast<size_t>(k) * 8 + sub;
                const Iq3sSubBlock sb = iq3s_decode_sub(w[j], sub, grid_lut);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < m_valid) acc[c] = iq3s_dot_q8_acc(sb, xq + static_cast<size_t>(c) * n_q8 + q8_off, w[j].qhscd, acc[c]);
                }
            }
        }
    }
}

// Dense MMVQ, NC <= 8 columns in one pass over the weights (T 9..16: the launcher runs two chunks).  Grid (n_out + N_WARPS - 1) / N_WARPS, block
// (32, N_WARPS).  Y is [T][n_out] fp32 (y = sum_k W[row, k] * x[t, k]), X the engine's q8_1 activation
// ([T][n_in/32] blocks, native_quantize_q8_1).  IQ2_S stages 8 KB LDS per block, IQ3_S 2 KB.
template <int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_iq2s_mmvq(const uint8_t* __restrict__ W, const block_q8_1* __restrict__ X, float* __restrict__ Y,
                 int n_in, int n_out, int m_valid) {
    GLIMMER_IQS_SHARED_ALIGN16(uint32_t, s_grid, kIq2sGridWords);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    iqs_stage_grid(iq2s_grid, s_grid, kIq2sGridWords / 2, warp * 32 + lane, 32 * N_WARPS);
    iqs_sync_lds();                                   // before any early return: the whole block stages
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    if (row >= n_out) return;

    const int n_kb  = n_in >> 8;
    const int n_q8  = n_in >> 5;
    const uint8_t* w_row = W + static_cast<size_t>(row) * static_cast<size_t>(n_kb) * kIq2sBytes;
    float acc[NC];
    iq2s_row_dot<NC>(w_row, X, n_kb, n_q8, lane, m_valid, reinterpret_cast<const uint2*>(s_grid), acc);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = iqs_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row] = s;
    }
}

template <int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_iq3s_mmvq(const uint8_t* __restrict__ W, const block_q8_1* __restrict__ X, float* __restrict__ Y,
                 int n_in, int n_out, int m_valid) {
    GLIMMER_IQS_SHARED_ALIGN16(uint32_t, s_grid, kIq3sGridWords);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    iqs_stage_grid(iq3s_grid, s_grid, kIq3sGridWords / 2, warp * 32 + lane, 32 * N_WARPS);
    iqs_sync_lds();
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    if (row >= n_out) return;

    const int n_kb  = n_in >> 8;
    const int n_q8  = n_in >> 5;
    const uint8_t* w_row = W + static_cast<size_t>(row) * static_cast<size_t>(n_kb) * kIq3sBytes;
    float acc[NC];
    iq3s_row_dot<NC>(w_row, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = iqs_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row] = s;
    }
}

// Host dispatchers - the glimmer mmvq calling convention (launch_fq4_mmvq / launch_dense_expdec_mmvq /
// launch_iq2xxs_mmvq): the raw weight pointer, the q8_1 activation, the fp32 Y [T][n_out], n_in = K, n_out = N,
// T columns.  false = shape not taken (caller falls through).
template <int NC>
inline void launch_iq2s_nc(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) {
    constexpr int NW_BIG = 4;
    if (n_out <= 512) {
        hipLaunchKernelGGL((k_iq2s_mmvq<NC, 1>), dim3(static_cast<unsigned>(n_out)), dim3(32, 1), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T);
    } else {
        hipLaunchKernelGGL((k_iq2s_mmvq<NC, NW_BIG>), dim3((static_cast<unsigned>(n_out) + NW_BIG - 1) / NW_BIG),
                           dim3(32, NW_BIG), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T);
    }
}

template <int NC>
inline void launch_iq3s_nc(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) {
    constexpr int NW_BIG = 4;
    if (n_out <= 512) {
        hipLaunchKernelGGL((k_iq3s_mmvq<NC, 1>), dim3(static_cast<unsigned>(n_out)), dim3(32, 1), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T);
    } else {
        hipLaunchKernelGGL((k_iq3s_mmvq<NC, NW_BIG>), dim3((static_cast<unsigned>(n_out) + NW_BIG - 1) / NW_BIG),
                           dim3(32, NW_BIG), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T);
    }
}

template <typename LaunchNC>
inline bool launch_iqs_impl(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream, LaunchNC launch_nc) {
    if (T < 1 || T > kMaxNC || (n_in & 255) != 0 || W == nullptr || X_q8_1 == nullptr || Y == nullptr) return false;
    const int n_q8 = n_in >> 5;
    if (T == 1)       launch_nc.template run<1>(W, X_q8_1, Y, n_in, n_out, T, stream);
    else if (T == 2)  launch_nc.template run<2>(W, X_q8_1, Y, n_in, n_out, T, stream);
    else if (T <= 4)  launch_nc.template run<4>(W, X_q8_1, Y, n_in, n_out, T, stream);
    else {
        // T 9..16: two 8-column chunk launches - the engine's own chunked structure for T > 8 today (its iq_mmvq
        // calls re-stream the weights per chunk), so this is not a regression vs the shipped path, and the
        // NC = 16 single-pass instantiation would need 66-70 VGPR (above the 64-VGPR budget here).  Each column's
        // fp32 chain is unchanged, so the outputs stay bitwise with the shipped path for every T <= 16.
        launch_nc.template run<8>(W, X_q8_1, Y, n_in, n_out, 8, stream);
        launch_nc.template run<8>(W, static_cast<const uint8_t*>(X_q8_1) + static_cast<size_t>(8) * n_q8 * 36,
                                  Y + static_cast<size_t>(8) * n_out,
                                  n_in, n_out, T - 8, stream);
    }
    return true;
}

struct Iq2sDispatch {
    template <int NC>
    inline void run(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) const {
        launch_iq2s_nc<NC>(W, X_q8_1, Y, n_in, n_out, T, stream);
    }
};
struct Iq3sDispatch {
    template <int NC>
    inline void run(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) const {
        launch_iq3s_nc<NC>(W, X_q8_1, Y, n_in, n_out, T, stream);
    }
};

inline bool launch_iq2s_mmvq(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) {
    return launch_iqs_impl(W, X_q8_1, Y, n_in, n_out, T, stream, Iq2sDispatch{});
}
inline bool launch_iq3s_mmvq(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) {
    return launch_iqs_impl(W, X_q8_1, Y, n_in, n_out, T, stream, Iq3sDispatch{});
}
// ggml_type 21 (IQ3_S) or 22 (IQ2_S), false otherwise - the engine dispatch's one-line form.
inline bool launch_iqs_mmvq(int ggml_type, const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) {
    if (ggml_type == 21) return launch_iq3s_mmvq(W, X_q8_1, Y, n_in, n_out, T, stream);
    if (ggml_type == 22) return launch_iq2s_mmvq(W, X_q8_1, Y, n_in, n_out, T, stream);
    return false;
}

} // namespace strata::glimmer::iqs

#endif // STRATA_GLIMMER_HIP
