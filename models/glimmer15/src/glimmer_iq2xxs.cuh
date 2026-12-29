#pragma once
// engine/src/glimmer15/glimmer_iq2xxs.cuh
// Native Wave32 RDNA2 (gfx1030/1031/1032) dense MMVQ for GGML type 16 (IQ2_XXS): the decode path of the Muse-Glimmer 1.5
// IQ2_XXS build (Muse-Glimmer-1.5-30B-IQ2_XXS.gguf, 8.63 GB, 2.0625 bpw).
//
// 23.12., PLAN.md 4p: the build runs whole on the RX 6800 but decodes at ~229 GB/s effective (37.1 ms/step) where the FQ4
// build reaches ~340.  The engine's HIP dispatch has no type-16 case of its own: is_iq_type(16) is true, so M=1 falls to
// strata::kernels::iq_mmvq -> mmvq_multi_kernel<16, NC, /*STAGE_GRID=*/false, true> (iq_kernels.cu).  Its gfx1030 code
// object (rung-1 build, llvm-objdump): 50 VGPR, 0 LDS; per 32 weights per lane 11 global loads - 3 narrow non-temporal weight
// loads (the 66-B super-block only ever aligns the qs words to 2 B), 4 DEPENDENT grid lookups from GLOBAL memory (the LDS
// staging there is opt-in, STRATA_IQ_STAGE_GRID_MMVQ, off), 3 activation loads - 6 s_waitcnt a loop body, and 8 quarter-rate
// v_mul_lo_u32 for b * 0xFF.  Index load -> grid load -> dot is a two-deep dependent memory chain per step: the kernel is
// decode-latency-bound, not bandwidth-bound.
//
// This file keeps the glimmer row/tile convention of k_fq4_mmvq / k_dense_expdec_mmvq (glimmer_int4_rdna2.cuh,
// glimmer_expdec_rdna2.cuh): one wave per output row, N_WARPS rows per block, 4 super-blocks per wave step (kb_off = lane >> 3),
// one 32-weight sub-block per lane (sub = lane & 7), sdot4 against the engine's own q8_1 activation, DPP row_xmask sum.  That
// is also mmvq_multi_kernel's own mapping (its k = lane + 32j is kbx = (lane >> 3) + 4j, sub = lane & 7), so the per-lane
// fp32 chain and the xor-16/8/4/2/1 tree are the SAME sums in the SAME order -> bitwise equal to today's path for every T <= 16
// (the shipped code object contracts `s += d * sumi` into v_fmac_f32; fmaf here is that contraction, see the test's
// ref_kernel_order).  What changes is only how the bytes and the codebook reach the VALU:
//
//   * ONE 8-byte load per 32 weights: aux0 = 4 grid indices, aux1 = 4 x 7-bit sign patterns | scale << 28.  The qs words sit at
//     2 mod 4 for odd super-blocks; LLVM's AMDGPU target allows unaligned global vector loads (allowsMisalignedMemoryAccesses,
//     the shipped kernel already issues 2-mod-4 global_load_dword) so the dwordx2 is not split.  GLIMMER_IQ2XXS_WIDE_LOAD=0 takes
//     four ushort loads instead (bitwise the same result).
//   * the 256 x 8 B codebook (iq2xxs_grid) staged into 2 KB LDS once per block (one LDS-only barrier, as every EXPDEC kernel);
//     a lookup is a ds_read_b64, no global round trip, nothing competing with the weight stream in L1.
//   * a software prefetch of the weight words: the loop is an explicit 4-step group (16 super-blocks, 1056 B per wave) over 4
//     static buffers, the load for step k + 12 issued at the start of step k into the buffer step k - 4 vacated (a register
//     rotation compiles to v_mov copies and a wait hoisted to the loop top = one step of cover; the static form keeps the
//     waits ~3 steps after the issue).  Non-temporal (glc slc) like every glimmer weight stream, so the q8_1 activation
//     (3 cached loads a step) stays L1-resident.  8 weight-load instructions per 128 weights per lane (today: 28).
//   * the reference integer dot unchanged: 8 x v_dot4_i32_i8, sumi = sumi * ls / 8 (v_mul_i32_i24: |sumi * ls| < 2^23), d = f32(dw)
//     * f32(dx) exactly via v_dot2c_f32_f16, acc = fma(d, sumi, acc).  The sign negate m = b * 0xFF is one v_perm_b32 over a
//     {0x00, 0xFF} pair (upstream #9510's form): LLVM folds (b << 8) - b back into the quarter-rate v_mul_lo_u32.
//     ~110 instructions per 32-weight step per lane, 16 of them scalar (today: ~145, 6 s_waitcnt on a dependent global chain).
//
// Resources (gfx1030 code object of the test, NC = 1): see docs/dev-log/attend-plan/Q-glimmer-iq2xxs-path.md.
// Note: 0-GPU verified (compile + VGPR/SGPR/spill + objdump); the run gates are in tests/hip/glimmer_iq2xxs_test.cpp.

#include "glimmer_hip_compat.cuh"

#if defined(STRATA_GLIMMER_HIP)

#include "strata/kernels/dp4a.hpp"
#include "strata/hip_compat/intrinsics.hpp"
#include <hip/hip_fp16.h>
#include <cstdint>

// The IQ2_XXS codebook and block structs, as every IQ kernel in the tree gets them (glimmer_expdec_rdna2.cuh).
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

// #778: `__shared__ alignas(16)` does not compile for gfx1030 (HIP); the attribute after the declarator does.
#define GLIMMER_IQ2_SHARED_ALIGN16(T, name, ...) __shared__ T name[__VA_ARGS__] __attribute__((aligned(16)))

#ifndef GLIMMER_IQ2XXS_WIDE_LOAD
#define GLIMMER_IQ2XXS_WIDE_LOAD 1   // 1: one 8-B load per sub-block; 0: four ushort loads (the shipped kernel's granularity)
#endif

namespace strata::glimmer::iq2xxs {

static_assert(sizeof(block_iq2_xxs) == 66, "IQ2_XXS super-block: fp16 d + 32 x uint16 = 66 B for 256 weights (2.0625 bpw)");
static_assert(sizeof(block_q8_1) == 36, "q8_1 block: half2 ds + 32 x int8 = 36 B");

constexpr int kQk         = 256;   // weights per super-block
constexpr int kBlockBytes = 66;
constexpr int kGridWords  = 512;   // iq2xxs_grid: 256 entries x 8 B (uint64) = 2 KB = 512 words
constexpr int kMaxNC      = 16;    // T = 1..16 in one launch: the engine's decode + DFlash-2 verify window

#if defined(__HIPCC__) && !defined(STRATA_NO_NT_WEIGHTS)
#define GLIMMER_IQ2_NT(p) __builtin_nontemporal_load(p)
#else
#define GLIMMER_IQ2_NT(p) (*(p))
#endif

__device__ __forceinline__ void iq2_sync_lds() {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");   // #3259: the staging barrier only needs LDS visibility
#else
    __syncthreads();
#endif
}

// xor-16 (ds_bpermute) + row_xmask 8/4/2/1: the same addition tree as fq4_warp_sum_dpp / ed_warp_sum_dpp and as s26ts::tplain<16>
// (fp add commutes bitwise, so x + y == y + x at every level).
__device__ __forceinline__ float iq2_warp_sum_dpp(float v) {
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

// The 8 B of one 32-weight sub-block: q.x = 4 grid indices (one per 8 weights), q.y = 4 x 7-bit signs | 4-bit scale << 28.
struct __attribute__((aligned(8))) SubWords { uint32_t q0, q1; };

// The 8 B sit at 2 mod 4 for odd super-blocks (66-B stride); see the header for the alignment argument.
__device__ __forceinline__ SubWords iq2_load_sub(const block_iq2_xxs* __restrict__ bq, int sub) {
    const uint16_t* p = bq->qs + 4 * sub;
    SubWords r;
#if GLIMMER_IQ2XXS_WIDE_LOAD
    const unsigned long long v = GLIMMER_IQ2_NT(reinterpret_cast<const unsigned long long*>(p));
    r.q0 = static_cast<uint32_t>(v);
    r.q1 = static_cast<uint32_t>(v >> 32);
#else
    r.q0 = static_cast<uint32_t>(GLIMMER_IQ2_NT(p + 0)) | (static_cast<uint32_t>(GLIMMER_IQ2_NT(p + 1)) << 16);
    r.q1 = static_cast<uint32_t>(GLIMMER_IQ2_NT(p + 2)) | (static_cast<uint32_t>(GLIMMER_IQ2_NT(p + 3)) << 16);
#endif
    return r;
}

__device__ __forceinline__ uint32_t iq2_load_d(const block_iq2_xxs* __restrict__ bq) {
    return static_cast<uint32_t>(GLIMMER_IQ2_NT(reinterpret_cast<const uint16_t*>(&bq->d)));   // raw fp16 bits
}

// Codebook staging: 2 KB per block, 8 B a thread (128 threads: one dwordx2 + one ds_write_b64 each; fewer threads loop).
// A plain (cached) load: every block of the grid reads the same 2 KB, so it is an L1/L2/Infinity-Cache hit after the first.
__device__ __forceinline__ void iq2_stage_grid(uint32_t* __restrict__ s_grid, int tid, int nthreads) {
    const uint2* src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    uint2* dst = reinterpret_cast<uint2*>(s_grid);
#pragma unroll
    for (int i = tid; i < kGridWords / 2; i += nthreads) dst[i] = src[i];
}

// One sub-block decoded for the integer dot: 8 signed codebook words (v_dot4_i32_i8 operands) + the odd scale ls = 2*s + 1.
// This is vec_dot_iq2_xxs_q8_1's decode (iq_vecdot.cuh:94-118, Split<16>::load) on an LDS codebook:
//   sg  = ksigns_iq2xs[v] = v | (popcount(v) & 1) << 7   (the 7-bit pattern with an even-parity 8th sign)
//   g   = (grid ^ m) + b: byte i negated where sign bit i is set; codebook bytes are 1..62, so (g ^ 0xFF) + 1 = 256 - g never
//         carries into the next byte.  m = b * 0xFF with b's bytes in {0, 1} is one v_perm_b32 over a {0x00, 0xFF} pair - the
//         form of upstream #9510's iq_sign_negate4 - because LLVM canonicalises (b << 8) - b back into b * 255 and emits the
//         quarter-rate v_mul_lo_u32 (the shipped kernel: 8 of them per 32 weights).
struct SubBlock { int g[8]; int ls; };

__device__ __forceinline__ int iq2_sign_negate4(uint32_t grid, uint32_t nib) {
    const uint32_t b = __umul24(nib & 0xFu, 0x204081u) & 0x01010101u;     // sign bit i -> byte i (0 or 1); the & 0xF is required:
    const uint32_t m = __builtin_amdgcn_perm(0u, 0x0000FF00u, b);          // v_perm_b32: 0x00, or 0xFF where b = 1   // without it nib bit 0 (x 0x80 -> bit 7) and nib bit 7 (x 0x01 -> bit 7) carry into byte 1 (host-checked 23.12.)
    return static_cast<int>((grid ^ m) + b);
}

__device__ __forceinline__ SubBlock iq2_decode_sub(uint32_t q0, uint32_t q1, const uint2* __restrict__ grid_lut) {
    SubBlock r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 gp = grid_lut[(q0 >> (8 * l)) & 0xFFu];               // ds_read_b64
        const uint32_t v = (q1 >> (7 * l)) & 0x7Fu;
        const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
        r.g[2 * l + 0] = iq2_sign_negate4(gp.x, sg);
        r.g[2 * l + 1] = iq2_sign_negate4(gp.y, sg >> 4);
    }
    r.ls = static_cast<int>(q1 >> 27) | 1;                                // (scale * 2 + 1)
    return r;
}

// vec_dot_iq2_xxs_q8_1's arithmetic against one q8_1 block, accumulated: the dot's integer part is order-free, the rest is
// exactly the reference's operations in the reference's order, with the shipped kernel's fma contraction of `acc += d * sumi`.
__device__ __forceinline__ float iq2_dot_q8_acc(const SubBlock& w, const block_q8_1* __restrict__ bq8, uint32_t dw_bits, float acc) {
    const int* u = reinterpret_cast<const int*>(bq8->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sumi = STRATA_DP4A(w.g[j], u[j], sumi);   // v_dot4c_i32_i8 x8: |sumi| <= 32 * 62 * 127 < 2^18
    sumi = __mul24(sumi, w.ls) / 8;                                       // v_mul_i32_i24 (exact, < 2^23), C truncation toward zero as the reference
    const float d = strata_scale_mul_f16(__ushort_as_half(static_cast<unsigned short>(dw_bits)), bq8->ds);   // v_dot2c_f32_f16: f32(dw) * f32(dx), exact
    return fmaf(d, static_cast<float>(sumi), acc);                        // v_fmac_f32
}

// One row against NC q8_1 activations (columns c < m_valid), the whole wave: lane (kb_off, sub) takes sub-block `sub` of
// super-blocks kb_off, kb_off + 4, ...; per lane the fp32 chain runs kbx ascending, as row_dot_multi's k = lane + 32j does.
//
// Weight stream: 4 steps (16 super-blocks, 1056 B per wave) a loop iteration, 4 static buffers, the load for step k + 12
// issued at the start of step k into the buffer step k - 4 has just vacated (unroll 4 makes the rotation static: no register
// copies for the scheduler to hoist a wait to).  A step's words are therefore 2 whole steps (>= ~500 cycles) in flight before
// their first use - the DRAM latency under load - instead of the one step a 3-deep register rotation compiles to.
template <int NC>
__device__ __forceinline__ void iq2_row_dot(
    const uint8_t* __restrict__ w_row, const block_q8_1* __restrict__ xq,
    int n_kb, int n_q8, int lane, int m_valid, const uint32_t* __restrict__ s_grid, float (&acc)[NC])
{
    const int kb_off = lane >> 3;                     // 4 super-blocks per wave step: 264 B
    const int sub    = lane & 7;                      // this lane's 32-weight sub-block: qs[4*sub .. 4*sub+3]
    const uint2* grid_lut = reinterpret_cast<const uint2*>(s_grid);
    const block_iq2_xxs* bw = reinterpret_cast<const block_iq2_xxs*>(w_row);

#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    SubWords w[4] = {};
    uint32_t dd[4] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {                     // steps kb_off, +4, +8; the 4th buffer is first filled by step 0's prefetch
        if (kb_off + 4 * j < n_kb) { w[j] = iq2_load_sub(bw + kb_off + 4 * j, sub); dd[j] = iq2_load_d(bw + kb_off + 4 * j); }
    }
    for (int kbx = kb_off; kbx < n_kb; kbx += 16) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kbx + 4 * j;
            const int jp = (j + 3) & 3;               // the buffer of step k - 4 (consumed), refilled with step k + 12
            if (k + 12 < n_kb) { w[jp] = iq2_load_sub(bw + k + 12, sub); dd[jp] = iq2_load_d(bw + k + 12); }
            if (k < n_kb) {
                const SubBlock sb = iq2_decode_sub(w[j].q0, w[j].q1, grid_lut);
                const size_t q8_off = static_cast<size_t>(k) * 8 + sub;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < m_valid) acc[c] = iq2_dot_q8_acc(sb, xq + static_cast<size_t>(c) * n_q8 + q8_off, dd[j], acc[c]);
                }
            }
        }
    }
}

// Phase A: dense MMVQ, NC <= 16 columns in one pass over the weights.  Grid (n_out + N_WARPS - 1) / N_WARPS, block (32, N_WARPS).
// Y is [T][n_out] fp32 (y = sum_k W[row, k] * x[t, k]), X the engine's q8_1 activation ([T][n_in/32] blocks, native_quantize_q8_1).
template <int NC, int N_WARPS>
__global__ __launch_bounds__(32 * N_WARPS, (NC >= 16) ? 2 : 4)
void k_iq2xxs_mmvq(const uint8_t* __restrict__ W, const block_q8_1* __restrict__ X, float* __restrict__ Y,
                   int n_in, int n_out, int m_valid) {
    GLIMMER_IQ2_SHARED_ALIGN16(uint32_t, s_grid, kGridWords);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    iq2_stage_grid(s_grid, warp * 32 + lane, 32 * N_WARPS);
    iq2_sync_lds();                                   // before any early return: the whole block stages
    const int row = static_cast<int>(blockIdx.x) * N_WARPS + warp;
    if (row >= n_out) return;

    const int n_kb  = n_in >> 8;
    const int n_q8  = n_in >> 5;
    const uint8_t* w_row = W + static_cast<size_t>(row) * static_cast<size_t>(n_kb) * kBlockBytes;
    float acc[NC];
    iq2_row_dot<NC>(w_row, X, n_kb, n_q8, lane, m_valid, s_grid, acc);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = iq2_warp_sum_dpp(acc[c]);
        if (lane == 0 && c < m_valid) Y[static_cast<size_t>(c) * n_out + row] = s;
    }
}

// Host dispatcher - the glimmer mmvq calling convention (launch_fq4_mmvq / launch_dense_expdec_mmvq): the raw weight pointer,
// the q8_1 activation, the fp32 Y [T][n_out], n_in = K, n_out = N, T columns.  false = shape not taken (caller falls through).
template <int NC>
inline void launch_iq2xxs_nc(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) {
    // n_out <= 512 (the K/V projections: 256 rows): one row a block for the block count; else 4 rows a block as k_fq4_mmvq.
    constexpr int NW_BIG = 4;
    if (n_out <= 512) {
        hipLaunchKernelGGL((k_iq2xxs_mmvq<NC, 1>), dim3(static_cast<unsigned>(n_out)), dim3(32, 1), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T);
    } else {
        hipLaunchKernelGGL((k_iq2xxs_mmvq<NC, NW_BIG>), dim3((static_cast<unsigned>(n_out) + NW_BIG - 1) / NW_BIG),
                           dim3(32, NW_BIG), 0, stream,
                           static_cast<const uint8_t*>(W), static_cast<const block_q8_1*>(X_q8_1), Y, n_in, n_out, T);
    }
}

inline bool launch_iq2xxs_mmvq(const void* W, const void* X_q8_1, float* Y, int n_in, int n_out, int T, hipStream_t stream) {
    if (T < 1 || T > kMaxNC || (n_in & 255) != 0 || W == nullptr || X_q8_1 == nullptr || Y == nullptr) return false;
    if (T == 1)       launch_iq2xxs_nc<1>(W, X_q8_1, Y, n_in, n_out, T, stream);
    else if (T == 2)  launch_iq2xxs_nc<2>(W, X_q8_1, Y, n_in, n_out, T, stream);
    else if (T <= 4)  launch_iq2xxs_nc<4>(W, X_q8_1, Y, n_in, n_out, T, stream);
    else if (T <= 8)  launch_iq2xxs_nc<8>(W, X_q8_1, Y, n_in, n_out, T, stream);
    else              launch_iq2xxs_nc<16>(W, X_q8_1, Y, n_in, n_out, T, stream);
    return true;
}

} // namespace strata::glimmer::iq2xxs

#endif // STRATA_GLIMMER_HIP
