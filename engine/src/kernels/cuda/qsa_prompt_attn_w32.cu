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
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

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
__global__ void __launch_bounds__(NWT * 32) prompt_attn_w32_kernel(const float* __restrict__ q, QsaAttnPools p,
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
    for (int i = t; i < G * HD / 4; i += THREADS)
        reinterpret_cast<float4*>(&S.q[0][0])[i] = reinterpret_cast<const float4*>(q)[i];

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

template <int NWT, int MR>
bool launch_w32(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale = 1.0f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_w32_kernel<NWT, MR><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), NWT * 32, 0, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size,
            scale, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (w32): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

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
    if (!pools.k_pool || !pools.v_pool || pools.k_q || pools.v_q || pools.k_q4 || pools.v_q4 || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    return launch_w32<8, 2>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
