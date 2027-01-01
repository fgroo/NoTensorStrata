// src/kernels/cuda/qsa_prompt_attn_w32.cu - the prompt path's QSA attention on AMD RDNA in FP32 (wave32).
//
// A HIP build has no mma.sync, so the prompt path ran `qsa_decode_attn_batch` on every prompt: one block per (query,
// KV head, 64-cell chunk) whose scores take a warp reduction per (head, cell) over 16 head slots (8 of them zero padding
// at 8 query heads a KV head), then a merge kernel over the chunks.  On an RX 6800 (gfx1030) that is 15.9 % of a 16K
// prompt (962 ms of 6,053).  This kernel keeps the per-query selection and reads the same fp16 pools with one block per
// (query, KV head) that walks the selection in steps of CSC cells, each wave with its own online softmax:
//   * scores: lane = cell.  The lane loads its cell's K row from the pool into registers a cache line (32 dims) at a
//     time, converts 8 dims at a time and multiplies them into the G query heads' accumulators: every q value read
//     from shared memory feeds G independent FMAs, no cross-lane reduction, no padded heads;
//   * softmax: per wave and head - the step's maximum, the running maximum and rescale factor, the weights through the
//     fast exp (`__expf`, the decode kernel's) - written to the wave's own slice of shared memory (no barrier);
//   * p.v: lane = 8 consecutive dims x G heads.  A cell costs one 16-byte V load (the wave reads the row once), two
//     float4 broadcasts of its G weights and 8 x G FMAs into registers the wave keeps across the steps;
//   * the waves' partials (each with its own running max and sum) merge through shared memory with the log-sum-exp
//     rescale, the arithmetic of attn_merge_kernel over the chunks, MR heads a round.
// Every product and sum is FP32 on exactly the fp16 pool values the decode kernel reads; the sums run in another order
// (chains of 32 terms joined per slice, the running rescale), so the output differs from `qsa_decode_attn_batch` by
// rounding (~1e-6 of the scale).  qsa_prompt_attn_parity bounds it against FP64 and against the old kernel on gfx103x.
// STRATA_NO_WAVE32_PATTN=1 keeps the old kernel (no rebuild); wave64 devices keep it as well.
// STRATA_W32_QPACK (NVFP4 pools only, default ON; "0" turns it off): the fdot2 kernel's scores hold the Q of one 16-dim group for
// all G heads in registers across the head sweep instead of re-reading it from shared memory per head - the same
// dot chain, bit for bit (see score_row_qpack).
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/rdna2_cu_mode.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#if defined(__HIPCC__)
#include "nvfp4_rdna2.cuh"
#include "nvfp4_kdec_lean.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // 8 for Qwen4
static_assert(G >= 4 && G <= 16 && G % 4 == 0, "qsa_prompt_attn_w32: 4..16 query heads a KV head (the weight row of a cell)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && HD % 32 == 0, "qsa_prompt_attn_w32: head_dim 256");

constexpr int CSP = 32;      // cells a wave takes a step: one per lane
constexpr int VP = 4;        // p.v: cells whose V loads are in flight together
constexpr int SLICE = 32;    // K dims a lane holds in registers at a time: one 64-byte cache line

// The four 16-byte pieces of a K row - one cache line - issued together.  As plain loads the scheduler serializes
// them (load, wait, use: one L1 round trip each) and the step runs at the latency of 32 of them; with 16 bytes per
// lane per load the wave's instruction touches 32 lines, and a line once per burst is what keeps the L1 from
// thrashing (4x the Infinity Cache traffic otherwise).
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));   // a 16-byte load: one v[#:#+3] operand of the asm
__device__ __forceinline__ void ldK(const u32x4* p, u32x4* kd) {
    asm volatile("global_load_dwordx4 %0, %4 off\n"
                 "global_load_dwordx4 %1, %4 off offset:16\n"
                 "global_load_dwordx4 %2, %4 off offset:32\n"
                 "global_load_dwordx4 %3, %4 off offset:48\n"
                 : "=&v"(kd[0]), "=&v"(kd[1]), "=&v"(kd[2]), "=&v"(kd[3])
                 : "v"(p)
                 : "memory");
}
// The wait for the burst, tied to its registers: the FMAs that read them cannot be scheduled above it, and the
// compiler inserts no wait of its own for an asm's results.  A drain: letting the next line's four loads remain
// (vmcnt(4), a ping-pong without the copy) returned stale data in the parity test although a micro-test showed a
// wave's loads completing in issue order - not worth the hunt, the K latency is not what limits the kernel.
__device__ __forceinline__ void wait_loads(u32x4* kd) {
    asm volatile("s_waitcnt vmcnt(0)" : "+v"(kd[0]), "+v"(kd[1]), "+v"(kd[2]), "+v"(kd[3]) :: "memory");
}
// An offset that is always 0 and opaque to the optimizer: added to the address of a shared-memory read, it keeps the
// read behind the dot it follows (the scheduler hoists every plain LDS read of an unrolled body into one block).
__device__ __forceinline__ int after(float x) {
    int z;
    asm("v_and_b32 %0, %1, 0" : "=v"(z) : "v"(x));
    return z;
}
// after() of every s[0..GG-1] at once: one v_and_b32 with GG register inputs, so the scheduler can only place it
// after all GG heads' chains (their scale FMAs) - and whatever carries it (the next group's Q reads in the QPACK
// scores) cannot overlap one group's registers with the next's.  G != 8 falls back to a chain (not the live geometry).
template <int GG>
__device__ __forceinline__ int after_all(const float* s) {
    uint32_t z = __float_as_uint(s[GG - 1]);
#pragma unroll
    for (int h = GG - 2; h >= 0; --h) z |= __float_as_uint(s[h]);
    int r;
    asm("v_and_b32 %0, %1, 0" : "=v"(r) : "v"(z));
    return r;
}
template <>
__device__ __forceinline__ int after_all<8>(const float* s) {
    int r;
    asm("v_and_b32 %0, %8, 0" : "=v"(r) : "v"(s[0]), "v"(s[1]), "v"(s[2]), "v"(s[3]), "v"(s[4]), "v"(s[5]), "v"(s[6]), "v"(s[7]));
    return r;
}

// p.v: the fp16 V value (a half of the packed dword `h2`) times the fp32 weight, fused by v_fma_mix_f32 - the same
// bits as convert-then-fmaf (an fp16 -> fp32 conversion is exact), one instruction instead of two; the compiler
// fuses the scores' conversions by itself and these not (eight uses of each converted value)
__device__ __forceinline__ float fma_mix_lo(unsigned h2, float w, float acc) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(h2), "v"(w));
    return acc;
}
__device__ __forceinline__ float fma_mix_hi(unsigned h2, float w, float acc) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(h2), "v"(w));
    return acc;
}

// Wave32 XOR reductions via VALU cross-lane instructions (no ds_bpermute / LDS traffic).
__device__ __forceinline__ float shfl_xor16(float x) {
    uint32_t xi = __float_as_uint(x);
    uint32_t yi = __builtin_amdgcn_permlanex16(xi, xi, 0x76543210u, 0xfedcba98u, false, false);
    return __uint_as_float(yi);
}
__device__ __forceinline__ float wave_max_step16(float x) { return fmaxf(x, shfl_xor16(x)); }
__device__ __forceinline__ float wave_max_step8(float x) {
    asm("v_max_f32_dpp %0, %0, %0 row_ror:8" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_max_step4(float x) {
    asm("v_max_f32_dpp %0, %0, %0 dpp8:[4,5,6,7,0,1,2,3]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_max_step2(float x) {
    asm("v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_max_step1(float x) {
    asm("v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step16(float x) { return x + shfl_xor16(x); }
__device__ __forceinline__ float wave_sum_step8(float x) {
    asm("v_add_f32_dpp %0, %0, %0 row_ror:8" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step4(float x) {
    asm("v_add_f32_dpp %0, %0, %0 dpp8:[4,5,6,7,0,1,2,3]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step2(float x) {
    asm("v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step1(float x) {
    asm("v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2]" : "+v"(x));
    return x;
}

template <int NWT, int MR>
struct __align__(16) SmemW32 {
    union {
        float q[G][HD];               // the KV head's query heads, fp32: 8 x 1 KB
        float acc[NWT][MR][HD];       // a merge round: the waves' partial outputs for MR heads
    };
    float p[NWT][CSP][G + 4];         // the step's weights, cell-major (+4 floats avoids 8-bank ds_write_b128 conflicts)
    float m[NWT][G], l[NWT][G];       // the waves' running maxima and sums
};

template <int NWT, int MR>
__device__ __forceinline__ void prompt_attn_w32_impl(const float* __restrict__ q, QsaAttnPools p,
                                                     const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps,
                                                     int n_kv_heads, int page_size, float scale,
                                                     float* __restrict__ attn, int cap) {
    constexpr int THREADS = NWT * 32, CSC = NWT * CSP, NSL = HD / SLICE, KPS = SLICE / 8;
    __shared__ __align__(16) SmemW32<NWT, MR> S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
#if defined(__HIPCC__) && STRATA_NVFP4_HAS_FDOT2
    for (int i = t; i < G * HD / 4; i += THREADS) {
        const float4 f = reinterpret_cast<const float4*>(q)[i];
        const __half2 h0 = __floats2half2_rn(f.x, f.y);
        const __half2 h1 = __floats2half2_rn(f.z, f.w);
        uint2 u;
        u.x = __builtin_bit_cast(uint32_t, h0);
        u.y = __builtin_bit_cast(uint32_t, h1);
        reinterpret_cast<uint2*>(&S.q[0][0])[i] = u;
    }
#else
    for (int i = t; i < G * HD / 4; i += THREADS)
        reinterpret_cast<float4*>(&S.q[0][0])[i] = reinterpret_cast<const float4*>(q)[i];
#endif

    // the pool row (K and V share it) of cell c of this query's selection; -1 past the selection or for a block the
    // KV streaming left non-resident (its cells are masked: weight 0, as in the decode kernel)
    auto row_of = [&](int c) -> int {
        if (c >= n) return -1;
        const int cell = __ldg(ids + c);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (int) ((page * n_kv_heads + kvh) * page_size + cell % page_size) : -1;
    };
    const int c0 = warp * CSP + lane;   // the lane's cell in step st: c0 + st * CSC
    int r = row_of(c0);
    float acc[G][8];                    // p.v: dims 8 * lane .. 8 * lane + 7 of the lane's G heads
    if (lane < G) {                     // the wave's running maxima and sums (uniform across the wave) live in S.m / S.l
        for (int h = lane; h < G; h += 32) { S.m[warp][h] = -INFINITY; S.l[warp][h] = 0.0f; }
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    // One 32-dim slice of the lane's K row (kd: KPS 16-byte pieces) against the G heads: q read two (group, head)
    // pairs ahead from S.q, each read placed behind the dot before it through `after()` - the scheduler hoists every
    // plain LDS read of an unrolled body into one block otherwise (256 VGPRs, then spills).  A slice's partial sums
    // join the dot's running sum at the end (chains of 32 terms, not 256).  A lambda: the shared array's address
    // space must stay visible for the flat 32-bit index.
    auto score_slice = [&](const u32x4* kd, int qoff, float* s) {
        float sp[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sp[h] = 0.0f;
#if defined(__HIPCC__) && STRATA_NVFP4_HAS_FDOT2
        const uint32_t* qh_base = reinterpret_cast<const uint32_t*>(&S.q[0][0]);
        const int qoff_h2 = qoff >> 1;
        uint4 qv = *reinterpret_cast<const uint4*>(qh_base + qoff_h2);
        uint4 nv = *reinterpret_cast<const uint4*>(qh_base + qoff_h2 + HD / 2);
#pragma unroll
        for (int i = 0; i < KPS * G; ++i) {
            const int g8 = i / G, h = i % G, in = i + 2, gn = in / G, hn = in % G;
            float a = sp[h];
            a = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(qv.x), nvfp4::u32_to_fp16x2(kd[g8][0]), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(qv.y), nvfp4::u32_to_fp16x2(kd[g8][1]), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(qv.z), nvfp4::u32_to_fp16x2(kd[g8][2]), a);
            sp[h] = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(qv.w), nvfp4::u32_to_fp16x2(kd[g8][3]), a);
            qv = nv;
            if (in < KPS * G) {
                const int qn = hn * (HD / 2) + gn * 4 + qoff_h2 + after(sp[h]);
                nv = *reinterpret_cast<const uint4*>(qh_base + qn);
            }
        }
#else
        float4 qa, qb, na, nb;   // q of (group, head) i and i + 1: S.q[head][sl * SLICE + group * 8 .. +7]
        qa = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff);
        qb = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff + 4);
        na = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff + HD);
        nb = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff + HD + 4);
#pragma unroll
        for (int i = 0; i < KPS * G; ++i) {
            const int g8 = i / G, h = i % G, in = i + 2, gn = in / G, hn = in % G;   // constants once unrolled
            const uint32_t kw[4] = {kd[g8][0], kd[g8][1], kd[g8][2], kd[g8][3]};
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw[0]));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw[1]));
            const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kw[2]));
            const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kw[3]));
            const float kf[8] = {k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y};
            float a = fmaf(kf[0], qa.x, sp[h]);
            a = fmaf(kf[1], qa.y, a);
            a = fmaf(kf[2], qa.z, a);
            a = fmaf(kf[3], qa.w, a);
            a = fmaf(kf[4], qb.x, a);
            a = fmaf(kf[5], qb.y, a);
            a = fmaf(kf[6], qb.z, a);
            sp[h] = fmaf(kf[7], qb.w, a);
            qa = na;
            qb = nb;
            if (in < KPS * G) {   // a flat 32-bit index: the LDS address is one v_lshl_add on it
                const int qn = hn * HD + gn * 8 + qoff + after(sp[h]);
                na = *reinterpret_cast<const float4*>(&S.q[0][0] + qn);
                nb = *reinterpret_cast<const float4*>(&S.q[0][0] + qn + 4);
            }
        }
#endif
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] += sp[h];
        };

    const int nsteps = (n + CSC - 1) / CSC;
    __syncthreads();                    // q ready
    for (int st = 0; st < nsteps; ++st) {
        if (st * CSC + warp * CSP >= n) break;   // uniform: this wave's cells are all past the selection (the tail step)
        const uint32_t valid = __ballot_sync(0xffffffffu, r >= 0);   // cells with a resident pool row
        // scores: this lane's cell against the G heads, fp32 on the fp16 K values.  K one line at a time (a full
        // drain after its burst: see wait_loads); q: read two (group, head) pairs ahead from S.q, each read placed
        // behind the dot before it (after()).
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        if (r >= 0) {
            const u32x4* krow = reinterpret_cast<const u32x4*>(p.k_pool + (size_t) r * HD);
            u32x4 kd[KPS];
#pragma unroll 1
            for (int sl = 0; sl < NSL; ++sl) {
                ldK(krow + sl * KPS, kd);
                wait_loads(kd);
                score_slice(kd, sl * SLICE, s);
            }
        }
        const int rn = st + 1 < nsteps ? row_of(c0 + (st + 1) * CSC) : -1;   // the next step's lookups
        // online softmax per wave and head; the weights of the lane's cell go to the wave's slice of S.p.  The eight
        // heads' reductions are interleaved (independent shuffles back to back; a head's chain alone would stall the
        // wave on every step of it)
        float a[G], mx[G];
#pragma unroll
        for (int h = 0; h < G; ++h) a[h] = r >= 0 ? s[h] * scale : -INFINITY;
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = a[h];
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step16(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step8(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step4(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step2(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step1(mx[h]);
        float alpha[G], e[G], sum[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mo = S.m[warp][h], mn = fmaxf(mo, mx[h]);
            alpha[h] = mo == -INFINITY ? 0.0f : __expf(mo - mn);
            e[h] = a[h] == -INFINITY ? 0.0f : __expf(a[h] - mn);
            sum[h] = e[h];
            if (lane == 0) S.m[warp][h] = mn;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step16(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step8(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step4(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step2(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step1(sum[h]);
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < G; ++h) S.l[warp][h] = fmaf(S.l[warp][h], alpha[h], sum[h]);
        }
#pragma unroll
        for (int h4 = 0; h4 < G / 4; ++h4)
            *reinterpret_cast<float4*>(&S.p[warp][lane][4 * h4]) =
                make_float4(e[4 * h4], e[4 * h4 + 1], e[4 * h4 + 2], e[4 * h4 + 3]);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if (alpha[h] != 1.0f) {   // uniform across the wave
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] *= alpha[h];
            }
        }
        __syncwarp();
        // p.v: the wave's cells up to the last valid lane (the selection is a prefix of the lanes; a block the KV
        // streaming left non-resident is a hole with weight 0), VP at a time with their V loads issued together (one
        // row read per cell); the pool row of cell c comes from lane c (its own lookup).  Not unrolled: the compiler
        // would hold every group's V rows at once
        const int active = 32 - __clz(valid);
#pragma unroll 1
        for (int c = 0; c < active; c += VP) {
            u32x4 vd[VP];
#pragma unroll
            for (int j = 0; j < VP; ++j) {
                const int rc = __builtin_amdgcn_readlane(r, c + j);
                vd[j] = (u32x4) {0, 0, 0, 0};
                if (rc >= 0) vd[j] = *reinterpret_cast<const u32x4*>(p.v_pool + (size_t) rc * HD + lane * 8);
            }
#pragma unroll
            for (int j = 0; j < VP; ++j) {
                float4 w4[G / 4];
#pragma unroll
                for (int h4 = 0; h4 < G / 4; ++h4) w4[h4] = *reinterpret_cast<const float4*>(&S.p[warp][c + j][4 * h4]);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 wx = w4[h / 4];
                    const float w = (h & 3) == 0 ? wx.x : (h & 3) == 1 ? wx.y : (h & 3) == 2 ? wx.z : wx.w;
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[h][d] = (d & 1) ? fma_mix_hi(vd[j][d >> 1], w, acc[h][d]) : fma_mix_lo(vd[j][d >> 1], w, acc[h][d]);
                }
            }
        }
        r = rn;
    }
    // merge the waves' partials (attn_merge_kernel's arithmetic over its chunks), MR heads a round (unrolled: the
    // accumulators stay in registers); the running maxima and sums are already in S.m / S.l
    __syncthreads();                    // every wave is done reading q (S.acc shares its storage)
#pragma unroll
    for (int h = 0; h < G; h += MR) {
#pragma unroll
        for (int j = 0; j < MR; ++j)
#pragma unroll
            for (int d4 = 0; d4 < 2; ++d4) {
                const int d = lane * 8 + d4 * 4;
                *reinterpret_cast<float4*>(&S.acc[warp][j][d]) =
                    make_float4(acc[h + j][d4 * 4], acc[h + j][d4 * 4 + 1], acc[h + j][d4 * 4 + 2], acc[h + j][d4 * 4 + 3]);
            }
        __syncthreads();
        for (int i = t; i < MR * HD; i += THREADS) {
            const int hh = i / HD, d = i % HD;
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWT; ++w) M = fmaxf(M, S.m[w][h + hh]);
            float L = 0.0f, A = 0.0f;
#pragma unroll
            for (int w = 0; w < NWT; ++w) {
                if (S.l[w][h + hh] > 0.0f) {
                    const float wt = __expf(S.m[w][h + hh] - M);
                    L = fmaf(S.l[w][h + hh], wt, L);
                    A = fmaf(S.acc[w][hh][d], wt, A);
                }
            }
            attn[(size_t) (h + hh) * HD + d] = L > 0.0f ? A / L : 0.0f;
        }
        __syncthreads();
    }
}

// G > 8 (flash_next / q4_deep G=12, q4_mid / q4_big G=16) exceeds 32 KiB LDS / hits Trap B (159-160 VGPR) under CU mode.
template <int NWT, int MR>
__global__ void __launch_bounds__(NWT * 32) prompt_attn_w32_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps,
                                                                   int n_kv_heads, int page_size, float scale,
                                                                   float* __restrict__ attn, int cap) {
    prompt_attn_w32_impl<NWT, MR>(q, p, ids, steps, n_kv_heads, page_size, scale, attn, cap);
}

template <int NWT, int MR>
STRATA_RDNA2_CU_MODE __global__ void __launch_bounds__(NWT * 32) prompt_attn_w32_kernel_cu(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps,
                                                                   int n_kv_heads, int page_size, float scale,
                                                                   float* __restrict__ attn, int cap) {
    prompt_attn_w32_impl<NWT, MR>(q, p, ids, steps, n_kv_heads, page_size, scale, attn, cap);
}

template <int NWT, int MR>
bool launch_w32(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale = 1.0f / sqrtf((float) HD);
    constexpr bool kCuSafe = (G <= 8);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        if constexpr (kCuSafe) {
            prompt_attn_w32_kernel_cu<NWT, MR><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), NWT * 32, 0, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size,
                scale, attn + q0 * s.n_head * HD, (int) cap);
        } else {
            prompt_attn_w32_kernel<NWT, MR><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), NWT * 32, 0, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size,
                scale, attn + q0 * s.n_head * HD, (int) cap);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (w32): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

#if defined(__HIPCC__)
template <int NWT, int MR>
struct __align__(16) SmemFdot2 {
    union {
        uint32_t q[G][HD / 2];          // G * 128 * 4 B (fp16x2)
        float acc[NWT][MR][HD];         // merge partials
    };
    uint32_t p[NWT][CSP / 2][G];        // packed half2(P[2c], P[2c+1]) per head
    float m[NWT][G], l[NWT][G];
};

__device__ __forceinline__ uint32_t h2_to_u32(nvfp4::fp16x2_t v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

enum class W32KvMode { Fp16, Nvfp4, Int8 };

__device__ __forceinline__ nvfp4::fp16x2_t i8x2_to_fp16x2(uint32_t w) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
    uint32_t lo, hi;
    asm("v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
        "v_cvt_f16_i16_sdwa %1, sext(%2) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1\n\t"
        "v_pack_b32_f16 %0, %0, %1"
        : "=&v"(lo), "=&v"(hi)
        : "v"(w));
    return nvfp4::u32_to_fp16x2(lo);
#else
    const int16_t a = static_cast<int16_t>(static_cast<int8_t>(w & 0xffu));
    const int16_t b = static_cast<int16_t>(static_cast<int8_t>((w >> 8) & 0xffu));
    return (nvfp4::fp16x2_t){static_cast<_Float16>(a), static_cast<_Float16>(b)};
#endif
}

// QPACK (L1' of docs/dev-log/attend-plan/PLAN.md 4d): the NVFP4 scores with Q pre-packed per 16-dim group in VGPR.
// The default (false) is the shipped kernel, unchanged.
// Split into WGP and CU entry points so legacy Nvfp4 instantiations in the 129-160 VGPR cliff (e.g. KDEC=0 at
// 138-139 VGPR) stay in WGP mode (3 WG/WGP) while verified <=128 VGPR instantiations opt into CU mode (4 WG/WGP).
template <int NWT, int MR, W32KvMode MODE, bool QPACK = false, bool KDEC = false>
__device__ __forceinline__ void
prompt_attn_w32_fdot2_impl(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                           const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
                           float* __restrict__ attn, int cap) {
    constexpr int THREADS = NWT * 32, CSC = NWT * CSP, NSL = HD / SLICE, KPS = SLICE / 8;
    constexpr int NVFP4_ROW_BYTES = HD / 2 + HD / 16;   // 144 B for HD=256 (128 B E2M1 + 16 B UE4M3FN scales)
    __shared__ __align__(16) SmemFdot2<NWT, MR> S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;

    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const float4 qf = reinterpret_cast<const float4*>(q)[i];
        const __half2 h0 = __floats2half2_rn(qf.x, qf.y);
        const __half2 h1 = __floats2half2_rn(qf.z, qf.w);
        uint2 u;
        __builtin_memcpy(&u.x, &h0, 4);
        __builtin_memcpy(&u.y, &h1, 4);
        reinterpret_cast<uint2*>(&S.q[0][0])[i] = u;
    }

    auto row_of = [&](int c) -> int {
        if (c >= n || c >= cap) return -1;
        const int cell = __ldg(ids + c);
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (int) ((page * n_kv_heads + kvh) * page_size + cell % page_size) : -1;
    };
    const int c0 = warp * CSP + lane;
    int r = row_of(c0);
    float acc[G][8];
    if (lane < G) {
        for (int h = lane; h < G; h += 32) { S.m[warp][h] = -INFINITY; S.l[warp][h] = 0.0f; }
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;

    auto score_slice_fp16 = [&](const u32x4* kd, int qoff_h2, float* s) {
        float sp[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sp[h] = 0.0f;
        uint4 qa = *reinterpret_cast<const uint4*>(&S.q[0][0] + qoff_h2);
        uint4 na = *reinterpret_cast<const uint4*>(&S.q[0][0] + qoff_h2 + HD / 2);
#pragma unroll
        for (int i = 0; i < KPS * G; ++i) {
            const int g8 = i / G, h = i % G, in = i + 1;
            const u32x4 kw = kd[g8];
            float a = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(kw[0]), nvfp4::u32_to_fp16x2(qa.x), sp[h]);
            a = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(kw[1]), nvfp4::u32_to_fp16x2(qa.y), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(kw[2]), nvfp4::u32_to_fp16x2(qa.z), a);
            sp[h] = nvfp4::nvfp4_fdot2(nvfp4::u32_to_fp16x2(kw[3]), nvfp4::u32_to_fp16x2(qa.w), a);
            qa = na;
            if (in + 1 < KPS * G) {
                const int in2 = in + 1, gn2 = in2 / G, hn2 = in2 % G;
                const int qn = hn2 * (HD / 2) + gn2 * 4 + qoff_h2 + after(sp[h]);
                na = *reinterpret_cast<const uint4*>(&S.q[0][0] + qn);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] += sp[h];
    };

    auto score_g16_nvfp4 = [&](uint32_t w0, uint32_t w1, float sc, int qoff_h2, float* s) {
        uint4 qa = *reinterpret_cast<const uint4*>(&S.q[0][0] + qoff_h2);
        uint4 qb = *reinterpret_cast<const uint4*>(&S.q[0][0] + qoff_h2 + 4);
        if constexpr (KDEC) {   // L1'' (STRATA_W32_KDEC): one 12-VALU decode a word, the same fp16 bits as the four
            // unpacks (H-L1k-decode.md §4), decoded once a group; the chain below is the shipped one
            const nvfp4::kdec::Word8 k0 = nvfp4::kdec::kdec8_lean(w0), k1 = nvfp4::kdec::kdec8_lean(w1);
            nvfp4::fp16x2_t kk[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) { kk[i] = nvfp4::u32_to_fp16x2(k0.v[i]); kk[4 + i] = nvfp4::u32_to_fp16x2(k1.v[i]); }
            for (int h = 0; h < G; ++h) {
                float a = 0.0f;
                a = nvfp4::nvfp4_fdot2(kk[0], nvfp4::u32_to_fp16x2(qa.x), a);
                a = nvfp4::nvfp4_fdot2(kk[1], nvfp4::u32_to_fp16x2(qa.y), a);
                a = nvfp4::nvfp4_fdot2(kk[2], nvfp4::u32_to_fp16x2(qa.z), a);
                a = nvfp4::nvfp4_fdot2(kk[3], nvfp4::u32_to_fp16x2(qa.w), a);
                a = nvfp4::nvfp4_fdot2(kk[4], nvfp4::u32_to_fp16x2(qb.x), a);
                a = nvfp4::nvfp4_fdot2(kk[5], nvfp4::u32_to_fp16x2(qb.y), a);
                a = nvfp4::nvfp4_fdot2(kk[6], nvfp4::u32_to_fp16x2(qb.z), a);
                a = nvfp4::nvfp4_fdot2(kk[7], nvfp4::u32_to_fp16x2(qb.w), a);
                s[h] = fmaf(a, sc, s[h]);
                if (h + 1 < G) {
                    const int qn = (h + 1) * (HD / 2) + qoff_h2 + after(s[h]);
                    qa = *reinterpret_cast<const uint4*>(&S.q[0][0] + qn);
                    qb = *reinterpret_cast<const uint4*>(&S.q[0][0] + qn + 4);
                }
            }
            return;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float a = 0.0f;
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w0),       nvfp4::u32_to_fp16x2(qa.x), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w0 >> 8),  nvfp4::u32_to_fp16x2(qa.y), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w0 >> 16), nvfp4::u32_to_fp16x2(qa.z), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w0 >> 24), nvfp4::u32_to_fp16x2(qa.w), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w1),       nvfp4::u32_to_fp16x2(qb.x), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w1 >> 8),  nvfp4::u32_to_fp16x2(qb.y), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w1 >> 16), nvfp4::u32_to_fp16x2(qb.z), a);
            a = nvfp4::nvfp4_fdot2(nvfp4::nvfp4_unpack2_fp16x2(w1 >> 24), nvfp4::u32_to_fp16x2(qb.w), a);
            s[h] = fmaf(a, sc, s[h]);
            if (h + 1 < G) {
                const int qn = (h + 1) * (HD / 2) + qoff_h2 + after(s[h]);
                qa = *reinterpret_cast<const uint4*>(&S.q[0][0] + qn);
                qb = *reinterpret_cast<const uint4*>(&S.q[0][0] + qn + 4);
            }
        }
    };

    // QPACK: one 16-dim group of the lane's key against all G heads, decoded once for the 8 heads and tiled HSTEP=2
    // heads at a time so S.q reads stay in 16 VGPRs instead of 64.  Per head the chain is identical to score_g16_nvfp4
    // (8 dots from +0.0f in d order, then the group's scale FMA into s[h]), so outputs are bitwise unchanged.
    // `after_all<G>(s) << 2` is 0 at runtime, opaque to the optimizer, and 16-B aligned so reads lower to ds_read_b128;
    // chaining `z2` between head pairs prevents cross-pair hoisting and drops VGPRs from 145-146 (3 WG/WGP) to <=128
    // (4 WG/WGP), avoiding the gfx1030 CU-mode 129-160 VGPR occupancy cliff (3 -> 2 WG/WGP).
    // Note (gfx1030 measured): raw ds_read2_b32 (16.78 TB/s) beats ds_read_b128 (10.40 TB/s), and at equal 3 WG/WGP in
    // WGP mode asm ds_read2_b32 (`h2_b8_split`) beat the original ds_read_b128 kernel by -6.7% / -7.7%.  Here HSTEP=2
    // pure C++ + CU mode reaches the same peak (2.847 ms vs 2.853 ms) with zero inline asm by unlocking 4 WG/WGP.
    auto score_row_qpack = [&](const u32x4* kp, const uint32_t* sp, float* s) {
        const uint32_t* qb = &S.q[0][0];
        const uint32_t scw[4] = {sp[0], sp[1], sp[2], sp[3]};   // 16 UE4M3FN bytes: 4 groups a dword
        u32x4 kw[8];                                            // the row's 128 E2M1 bytes: 16 groups x 2 words
#pragma unroll
        for (int i = 0; i < 8; ++i) kw[i] = kp[i];
#pragma unroll
        for (int g = 0; g < HD / 16; ++g) {
            const int zb = g ? (after_all<G>(s) << 2) : 0;      // a multiple of 4 words: 16-B aligned to the optimizer
            const uint32_t w0 = kw[g >> 1][(g & 1) * 2], w1 = kw[g >> 1][(g & 1) * 2 + 1];
            const float sc = nvfp4::nvfp4_ue4m3_to_f32(scw[g >> 2] >> (8 * (g & 3)));
            nvfp4::fp16x2_t k2[8];
            if constexpr (KDEC) {   // L1'': one decode a word instead of four unpacks, the same fp16 bits
                const nvfp4::kdec::Word8 k0 = nvfp4::kdec::kdec8_lean(w0), k1 = nvfp4::kdec::kdec8_lean(w1);
#pragma unroll
                for (int i = 0; i < 4; ++i) { k2[i] = nvfp4::u32_to_fp16x2(k0.v[i]); k2[4 + i] = nvfp4::u32_to_fp16x2(k1.v[i]); }
            } else {
                k2[0] = nvfp4::nvfp4_unpack2_fp16x2(w0);      k2[1] = nvfp4::nvfp4_unpack2_fp16x2(w0 >> 8);
                k2[2] = nvfp4::nvfp4_unpack2_fp16x2(w0 >> 16); k2[3] = nvfp4::nvfp4_unpack2_fp16x2(w0 >> 24);
                k2[4] = nvfp4::nvfp4_unpack2_fp16x2(w1);      k2[5] = nvfp4::nvfp4_unpack2_fp16x2(w1 >> 8);
                k2[6] = nvfp4::nvfp4_unpack2_fp16x2(w1 >> 16); k2[7] = nvfp4::nvfp4_unpack2_fp16x2(w1 >> 24);
            }
#pragma unroll
            for (int hh = 0; hh < G; hh += 2) {
                const int z2 = hh ? (after_all<G>(s) << 2) : zb;
                uint4 qh[2][2];                                 // S.q[hh..hh+1][g * 8 .. g * 8 + 7]
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int h = hh + hi;
                    qh[hi][0] = *reinterpret_cast<const uint4*>(qb + h * (HD / 2) + g * 8 + z2);
                    qh[hi][1] = *reinterpret_cast<const uint4*>(qb + h * (HD / 2) + g * 8 + 4 + z2);
                }
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int h = hh + hi;
                    float a = 0.0f;
                    a = nvfp4::nvfp4_fdot2(k2[0], nvfp4::u32_to_fp16x2(qh[hi][0].x), a);
                    a = nvfp4::nvfp4_fdot2(k2[1], nvfp4::u32_to_fp16x2(qh[hi][0].y), a);
                    a = nvfp4::nvfp4_fdot2(k2[2], nvfp4::u32_to_fp16x2(qh[hi][0].z), a);
                    a = nvfp4::nvfp4_fdot2(k2[3], nvfp4::u32_to_fp16x2(qh[hi][0].w), a);
                    a = nvfp4::nvfp4_fdot2(k2[4], nvfp4::u32_to_fp16x2(qh[hi][1].x), a);
                    a = nvfp4::nvfp4_fdot2(k2[5], nvfp4::u32_to_fp16x2(qh[hi][1].y), a);
                    a = nvfp4::nvfp4_fdot2(k2[6], nvfp4::u32_to_fp16x2(qh[hi][1].z), a);
                    a = nvfp4::nvfp4_fdot2(k2[7], nvfp4::u32_to_fp16x2(qh[hi][1].w), a);
                    s[h] = fmaf(a, sc, s[h]);
                }
            }
        }
    };

    const int nsteps = n > 0 ? (n + CSC - 1) / CSC : 0;
    __syncthreads();
    for (int st = 0; st < nsteps; ++st) {
        if (st * CSC + warp * CSP >= n) break;
        const uint32_t valid = __ballot_sync(0xffffffffu, r >= 0);
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        if (r >= 0) {
            if constexpr (MODE == W32KvMode::Int8) {
                const uint32_t* qb = &S.q[0][0];
                const int8_t* krow = p.k_q + (size_t) r * HD;
                const uint16_t* srow = p.k_scale + (size_t) r * (HD / 64);
#pragma unroll 1
                for (int g64 = 0; g64 < HD / 64; ++g64) {
                    const float sc = __half2float(__ushort_as_half(__ldg(srow + g64)));
                    const u32x4* kp = reinterpret_cast<const u32x4*>(krow + g64 * 64);
                    float acc_g[G];
#pragma unroll
                    for (int h = 0; h < G; ++h) acc_g[h] = 0.0f;
#pragma unroll 1
                    for (int c16 = 0; c16 < 4; ++c16) {
                        const int qbase = g64 * 32 + c16 * 8;
                        const u32x4 kw = kp[c16];
                        nvfp4::fp16x2_t k2[8];
                        k2[0] = i8x2_to_fp16x2(kw[0]);
                        k2[1] = i8x2_to_fp16x2(kw[0] >> 16);
                        k2[2] = i8x2_to_fp16x2(kw[1]);
                        k2[3] = i8x2_to_fp16x2(kw[1] >> 16);
                        k2[4] = i8x2_to_fp16x2(kw[2]);
                        k2[5] = i8x2_to_fp16x2(kw[2] >> 16);
                        k2[6] = i8x2_to_fp16x2(kw[3]);
                        k2[7] = i8x2_to_fp16x2(kw[3] >> 16);
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const int zb = h ? (after(acc_g[h - 1]) << 2) : (c16 ? (after_all<G>(acc_g) << 2) : 0);
                            const int qn = h * (HD / 2) + qbase + zb;
                            const uint4 qa = *reinterpret_cast<const uint4*>(qb + qn);
                            const uint4 qb4 = *reinterpret_cast<const uint4*>(qb + qn + 4);
                            float a = acc_g[h];
                            a = nvfp4::nvfp4_fdot2(k2[0], nvfp4::u32_to_fp16x2(qa.x), a);
                            a = nvfp4::nvfp4_fdot2(k2[1], nvfp4::u32_to_fp16x2(qa.y), a);
                            a = nvfp4::nvfp4_fdot2(k2[2], nvfp4::u32_to_fp16x2(qa.z), a);
                            a = nvfp4::nvfp4_fdot2(k2[3], nvfp4::u32_to_fp16x2(qa.w), a);
                            a = nvfp4::nvfp4_fdot2(k2[4], nvfp4::u32_to_fp16x2(qb4.x), a);
                            a = nvfp4::nvfp4_fdot2(k2[5], nvfp4::u32_to_fp16x2(qb4.y), a);
                            a = nvfp4::nvfp4_fdot2(k2[6], nvfp4::u32_to_fp16x2(qb4.z), a);
                            acc_g[h] = nvfp4::nvfp4_fdot2(k2[7], nvfp4::u32_to_fp16x2(qb4.w), a);
                        }
                    }
#pragma unroll
                    for (int h = 0; h < G; ++h) s[h] = fmaf(acc_g[h], sc, s[h]);
                }
            } else if constexpr (MODE == W32KvMode::Nvfp4) {
                const uint8_t* krow = p.k_nvfp4 + (size_t) r * NVFP4_ROW_BYTES;
                const u32x4* kp = reinterpret_cast<const u32x4*>(krow);
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(krow + HD / 2);
                if constexpr (QPACK) {
                    score_row_qpack(kp, sp, s);
                } else {
#pragma unroll 1
                for (int g64 = 0; g64 < 4; ++g64) {
                    const uint32_t sc4 = sp[g64];
                    const u32x4 ka = kp[g64 * 2 + 0];
                    const u32x4 kb = kp[g64 * 2 + 1];
                    const int base_g = g64 * 4;
                    score_g16_nvfp4(ka[0], ka[1], nvfp4::nvfp4_ue4m3_to_f32(sc4),       (base_g + 0) * 8, s);
                    score_g16_nvfp4(ka[2], ka[3], nvfp4::nvfp4_ue4m3_to_f32(sc4 >> 8),  (base_g + 1) * 8, s);
                    score_g16_nvfp4(kb[0], kb[1], nvfp4::nvfp4_ue4m3_to_f32(sc4 >> 16), (base_g + 2) * 8, s);
                    score_g16_nvfp4(kb[2], kb[3], nvfp4::nvfp4_ue4m3_to_f32(sc4 >> 24), (base_g + 3) * 8, s);
                }
                }
            } else {
                const u32x4* krow = reinterpret_cast<const u32x4*>(p.k_pool + (size_t) r * HD);
                u32x4 kd[KPS];
#pragma unroll 1
                for (int sl = 0; sl < NSL; ++sl) {
                    ldK(krow + sl * KPS, kd);
                    wait_loads(kd);
                    score_slice_fp16(kd, sl * (SLICE / 2), s);
                }
            }
        }
        const int rn = st + 1 < nsteps ? row_of(c0 + (st + 1) * CSC) : -1;
        float a[G], mx[G];
#pragma unroll
        for (int h = 0; h < G; ++h) a[h] = r >= 0 ? s[h] * scale : -INFINITY;
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = a[h];
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step16(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step8(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step4(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step2(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step1(mx[h]);
        float alpha[G], e[G], sum[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mo = S.m[warp][h], mn = fmaxf(mo, mx[h]);
            alpha[h] = mo == -INFINITY ? 0.0f : __expf(mo - mn);
            e[h] = a[h] == -INFINITY ? 0.0f : __expf(a[h] - mn);
            sum[h] = e[h];
            if (lane == 0) S.m[warp][h] = mn;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step16(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step8(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step4(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step2(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step1(sum[h]);
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < G; ++h) S.l[warp][h] = fmaf(S.l[warp][h], alpha[h], sum[h]);
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float e_partner = __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(e[h]), 0x161, 0xf, 0xf, false));
            if ((lane & 1) == 0) {
                const __half2 ph = __floats2half2_rn(e[h], e_partner);
                uint32_t pu;
                __builtin_memcpy(&pu, &ph, 4);
                S.p[warp][lane >> 1][h] = pu;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if (alpha[h] != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] *= alpha[h];
            }
        }
        __syncwarp();
        const int active = 32 - __clz(valid);
        constexpr int VP_M = (MODE == W32KvMode::Int8) ? 2 : VP;
#pragma unroll 1
        for (int c = 0; c < active; c += VP_M) {
            u32x4 vd[VP_M];
            uint32_t vnib[VP_M];
            uint2 vq8[VP_M];
            nvfp4::fp16x2_t vsc[VP_M];
#pragma unroll
            for (int j = 0; j < VP_M; ++j) {
                const int rc = __builtin_amdgcn_readlane(r, c + j);
                if constexpr (MODE == W32KvMode::Int8) {
                    vq8[j] = make_uint2(0u, 0u);
                    vsc[j] = (nvfp4::fp16x2_t){(_Float16)0.0f, (_Float16)0.0f};
                    if (rc >= 0) {
                        vq8[j] = *reinterpret_cast<const uint2*>(p.v_q + (size_t) rc * HD + lane * 8);
                        const _Float16 scf = __ushort_as_half(__ldg(p.v_scale + (size_t) rc * (HD / 64) + (lane >> 3)));
                        vsc[j] = (nvfp4::fp16x2_t){scf, scf};
                    }
                } else if constexpr (MODE == W32KvMode::Nvfp4) {
                    vnib[j] = 0u;
                    vsc[j] = (nvfp4::fp16x2_t){(_Float16)0.0f, (_Float16)0.0f};
                    if (rc >= 0) {
                        const uint8_t* vr = p.v_nvfp4 + (size_t) rc * NVFP4_ROW_BYTES;
                        vnib[j] = *reinterpret_cast<const uint32_t*>(vr + lane * 4);
                        const _Float16 scf = (_Float16) nvfp4::nvfp4_ue4m3_to_f32(vr[HD / 2 + (lane >> 1)]);
                        vsc[j] = (nvfp4::fp16x2_t){scf, scf};
                    }
                } else {
                    vd[j] = (u32x4){0, 0, 0, 0};
                    if (rc >= 0) vd[j] = *reinterpret_cast<const u32x4*>(p.v_pool + (size_t) rc * HD + lane * 8);
                }
            }
#pragma unroll
            for (int j = 0; j < VP_M; j += 2) {
                const int pair_idx = (c + j) >> 1;
                uint32_t pw[G];
#pragma unroll
                for (int hg = 0; hg < G / 4; ++hg) {
                    const uint4 px = *reinterpret_cast<const uint4*>(&S.p[warp][pair_idx][hg * 4]);
                    pw[hg * 4 + 0] = px.x;
                    pw[hg * 4 + 1] = px.y;
                    pw[hg * 4 + 2] = px.z;
                    pw[hg * 4 + 3] = px.w;
                }
                nvfp4::fp16x2_t vp[8];
                nvfp4::kdec::Word8 va, vb;
                if constexpr (MODE == W32KvMode::Nvfp4 && KDEC) { va = nvfp4::kdec::kdec8_lean(vnib[j]); vb = nvfp4::kdec::kdec8_lean(vnib[j + 1]); }   // L1''
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t au, bu;
                    if constexpr (MODE == W32KvMode::Int8) {
                        const uint32_t pa = (w < 2) ? (vq8[j].x >> (w * 16)) : (vq8[j].y >> ((w - 2) * 16));
                        const uint32_t pb = (w < 2) ? (vq8[j + 1].x >> (w * 16)) : (vq8[j + 1].y >> ((w - 2) * 16));
                        au = h2_to_u32(i8x2_to_fp16x2(pa) * vsc[j]);
                        bu = h2_to_u32(i8x2_to_fp16x2(pb) * vsc[j + 1]);
                    } else if constexpr (MODE == W32KvMode::Nvfp4) {
                        nvfp4::fp16x2_t a, b;
                        if constexpr (KDEC) {   // the same fp16 values as the two unpacks, one decode a word
                            a = nvfp4::u32_to_fp16x2(va.v[w]) * vsc[j];
                            b = nvfp4::u32_to_fp16x2(vb.v[w]) * vsc[j + 1];
                        } else {
                            a = nvfp4::nvfp4_unpack2_fp16x2(vnib[j] >> (w * 8)) * vsc[j];
                            b = nvfp4::nvfp4_unpack2_fp16x2(vnib[j + 1] >> (w * 8)) * vsc[j + 1];
                        }
                        au = h2_to_u32(a);
                        bu = h2_to_u32(b);
                    } else {
                        au = vd[j][w];
                        bu = vd[j + 1][w];
                    }
                    vp[2 * w + 0] = nvfp4::u32_to_fp16x2(__builtin_amdgcn_perm(bu, au, 0x05040100u));
                    vp[2 * w + 1] = nvfp4::u32_to_fp16x2(__builtin_amdgcn_perm(bu, au, 0x07060302u));
                }
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const nvfp4::fp16x2_t wh2 = nvfp4::u32_to_fp16x2(pw[h]);
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[h][d] = nvfp4::nvfp4_fdot2(vp[d], wh2, acc[h][d]);
                }
            }
        }
        r = rn;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; h += MR) {
#pragma unroll
        for (int j = 0; j < MR; ++j)
#pragma unroll
            for (int d4 = 0; d4 < 2; ++d4) {
                const int d = lane * 8 + d4 * 4;
                *reinterpret_cast<float4*>(&S.acc[warp][j][d]) =
                    make_float4(acc[h + j][d4 * 4], acc[h + j][d4 * 4 + 1], acc[h + j][d4 * 4 + 2], acc[h + j][d4 * 4 + 3]);
            }
        __syncthreads();
        for (int i = t; i < MR * HD; i += THREADS) {
            const int hh = i / HD, d = i % HD;
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWT; ++w) M = fmaxf(M, S.m[w][h + hh]);
            float L = 0.0f, A = 0.0f;
#pragma unroll
            for (int w = 0; w < NWT; ++w) {
                if (S.l[w][h + hh] > 0.0f) {
                    const float wt = __expf(S.m[w][h + hh] - M);
                    L = fmaf(S.l[w][h + hh], wt, L);
                    A = fmaf(S.acc[w][hh][d], wt, A);
                }
            }
            attn[(size_t) (h + hh) * HD + d] = L > 0.0f ? A / L : 0.0f;
        }
        __syncthreads();
    }
}

template <int NWT, int MR, W32KvMode MODE, bool QPACK = false, bool KDEC = false>
__global__ void __launch_bounds__(NWT * 32)
prompt_attn_w32_fdot2_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                             const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
                             float* __restrict__ attn, int cap) {
    prompt_attn_w32_fdot2_impl<NWT, MR, MODE, QPACK, KDEC>(q, p, ids, steps, n_kv_heads, page_size, scale, attn, cap);
}

template <int NWT, int MR, W32KvMode MODE, bool QPACK = false, bool KDEC = false>
STRATA_RDNA2_CU_MODE __global__ void __launch_bounds__(NWT * 32)
prompt_attn_w32_fdot2_kernel_cu(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
                                float* __restrict__ attn, int cap) {
    prompt_attn_w32_fdot2_impl<NWT, MR, MODE, QPACK, KDEC>(q, p, ids, steps, n_kv_heads, page_size, scale, attn, cap);
}

template <int NWT, int MR, W32KvMode MODE, bool QPACK, bool KDEC>
bool launch_w32_fdot2_kernel(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                             const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale = 1.0f / sqrtf((float) HD);
    constexpr bool kCuSafe = (G <= 8) && ((MODE != W32KvMode::Nvfp4) || (QPACK && KDEC));
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        if constexpr (kCuSafe) {
            prompt_attn_w32_fdot2_kernel_cu<NWT, MR, MODE, QPACK, KDEC><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), NWT * 32, 0, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size,
                scale, attn + q0 * s.n_head * HD, (int) cap);
        } else {
            prompt_attn_w32_fdot2_kernel<NWT, MR, MODE, QPACK, KDEC><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), NWT * 32, 0, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size,
                scale, attn + q0 * s.n_head * HD, (int) cap);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (w32_fdot2): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// STRATA_W32_QPACK selects the Q pre-packed form (L1') for the NVFP4 pools: default ON (bitwise and 1.31x, 22.12.);
// "0" keeps the pre-L1' kernel.  Read once, like STRATA_W32_FDOT2 below.  The fp16/int8 kernels ignore QPACK/KDEC.
template <int NWT, int MR, W32KvMode MODE>
bool launch_w32_fdot2(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                      const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static const bool qpack = [] {
        const char* v = std::getenv("STRATA_W32_QPACK");   // default ON (owner, 22.12. 21:3x: bitwise and 1.31x): "0" turns it off
        return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
    }();
    // STRATA_W32_KDEC=1 (L1''): K and V decoded by nvfp4_kdec_lean.cuh's kdec8_lean (12 VALU a word against 33-34 here),
    // the same fp16 bits - composes with QPACK; default ON (bitwise); "0" keeps the engine decode.
    static const bool kdec = [] {
        const char* v = std::getenv("STRATA_W32_KDEC");   // default ON (owner, 22.12. 21:3x: bitwise, 1.49x with QPACK): "0" turns it off
        return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
    }();
    if constexpr (MODE == W32KvMode::Nvfp4) {
        if (qpack && kdec) return launch_w32_fdot2_kernel<NWT, MR, MODE, true, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
        if (qpack) return launch_w32_fdot2_kernel<NWT, MR, MODE, true, false>(q, pools, ids, steps, cap, s, attn, n_q, st);
        if (kdec) return launch_w32_fdot2_kernel<NWT, MR, MODE, false, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    return launch_w32_fdot2_kernel<NWT, MR, MODE, false, false>(q, pools, ids, steps, cap, s, attn, n_q, st);
}
#endif

}  // namespace

bool qsa_prompt_attn_batch_w32(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(__HIPCC__)
    if (n_q <= 0) return true;
    // the kernel is written for wave32 (a lane per cell, 32 cells a wave step): wave64 devices keep the old kernel
    static const bool usable = [] {
        const char* no = std::getenv("STRATA_NO_WAVE32_PATTN");
        if (no != nullptr && no[0] != '\0' && std::strcmp(no, "0") != 0) return false;
        int dev = 0, wave = 0;
        if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        if (hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        return wave == 32;
    }();
    if (!usable) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    static const bool fdot2_on = [] {
        const char* v = std::getenv("STRATA_W32_FDOT2");
        return v == nullptr || v[0] != '0';
    }();
    const bool pure_nvfp4 = pools.k_nvfp4 && pools.v_nvfp4 && !pools.k_pool && !pools.v_pool &&
                            !pools.k_q && !pools.v_q && !pools.k_q4 && !pools.v_q4;
    if (pure_nvfp4)
        return fdot2_on ? launch_w32_fdot2<8, 1, W32KvMode::Nvfp4>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream)
                        : false;
    const bool pure_int8 = pools.k_q && pools.v_q && pools.k_scale && pools.v_scale &&
                           !pools.k_pool && !pools.v_pool && !pools.k_nvfp4 && !pools.v_nvfp4 &&
                           !pools.k_q4 && !pools.v_q4;
    if (pure_int8)
        return fdot2_on ? launch_w32_fdot2<8, 1, W32KvMode::Int8>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream)
                        : false;
    const bool pure_fp16 = pools.k_pool && pools.v_pool && !pools.k_nvfp4 && !pools.v_nvfp4 &&
                           !pools.k_q && !pools.v_q && !pools.k_q4 && !pools.v_q4;
    if (!pure_fp16) return false;
    if (fdot2_on) return launch_w32_fdot2<8, 1, W32KvMode::Fp16>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
    return launch_w32<8, 2>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
