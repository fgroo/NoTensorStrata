// src/inkling2mini/dflash2_kernels.cu - the DFlash2 drafter's device kernels (HIP).
//
// The drafter's weights stay bf16 verbatim from the pack; activations are f32 with f32
// accumulation (a higher-precision form of the training's bf16 GEMMs - the acceptance-critical
// fidelity lives in the f32 tap rows, not here). Semantics follow llama.cpp's build_dflash2_conv
// / build_dflash2_selector and the dflash decoder graph (SPEC.md sections 2/3).

#include "strata/inkling2/dflash2_kernels.hpp"
#include "../../../primitives/draft/dflash2/dflash2.hpp"

#include <cmath>

namespace strata::inkling2 {
namespace df2k {
namespace {

__device__ __forceinline__ float bf16f(uint16_t h) {
    return strata::primitives::dflash2::bf16_to_f32(h);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- gemv: y[r][N] = W[N,K](bf16) . x[r][K], one block per (4 outputs, row) ----------------

constexpr int GEMV_TILE = 4;
__global__ void __launch_bounds__(256) gemv_bf16_kernel(const uint16_t* __restrict__ w,
                                                        const float* __restrict__ x, float* __restrict__ y,
                                                        int N, int K, int rows) {
    const int n0 = blockIdx.x * GEMV_TILE, r = blockIdx.y;
    if (n0 >= N || r >= rows) return;
    const float* xr = x + (size_t) r * K;
    float acc[GEMV_TILE] = {0.f, 0.f, 0.f, 0.f};
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float xv = xr[k];
        const uint16_t* wr = w + k;
#pragma unroll
        for (int j = 0; j < GEMV_TILE; ++j)
            if (n0 + j < N) acc[j] = fmaf(xv, bf16f(wr[(size_t)(n0 + j) * K]), acc[j]);
    }
    __shared__ float red[GEMV_TILE][8];
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < GEMV_TILE; ++j) {
        acc[j] = warp_sum(acc[j]);
        if (lane == 0) red[j][threadIdx.x >> 5] = acc[j];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 0; j < GEMV_TILE && n0 + j < N; ++j) {
            float t = 0.f;
            for (int i = 0; i < 8; ++i) t += red[j][i];
            y[(size_t) r * N + n0 + j] = t;
        }
    }
}

// ---- RMS norms ------------------------------------------------------------------------------

__global__ void rms_bf16w_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                 float* __restrict__ out, int E, float eps) {
    const float* xr = x + (size_t) blockIdx.x * E;
    float part = 0.f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) part = fmaf(xr[c], xr[c], part);
    part = warp_sum(part);
    __shared__ float warp[8];
    if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < 8; ++i) t += warp[i];
        warp[0] = 1.0f / sqrtf(t / (float) E + eps);
    }
    __syncthreads();
    float* orow = out + (size_t) blockIdx.x * E;
    for (int c = threadIdx.x; c < E; c += blockDim.x) orow[c] = xr[c] * warp[0] * bf16f(w[c]);
}

__global__ void rms_f32w_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                float* __restrict__ out, int E, float eps) {
    const float* xr = x + (size_t) blockIdx.x * E;
    float part = 0.f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) part = fmaf(xr[c], xr[c], part);
    part = warp_sum(part);
    __shared__ float warp[8];
    if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < 8; ++i) t += warp[i];
        warp[0] = 1.0f / sqrtf(t / (float) E + eps);
    }
    __syncthreads();
    float* orow = out + (size_t) blockIdx.x * E;
    for (int c = threadIdx.x; c < E; c += blockDim.x) orow[c] = xr[c] * warp[0] * w[c];
}

// x[r][H][D] in place with the [D] bf16 weight, one block per row (128 threads = 4 warps:
// the final sum reads only the warps the block has, or uninitialized shared garbage scales
// rows 1..N by up to ~1% - the acceptance killer's co-conspirator)
__global__ void rms_heads_kernel(float* __restrict__ x, const uint16_t* __restrict__ w,
                                 int H, int D, float eps) {
    float* xr = x + (size_t) blockIdx.x * H * D;
    __shared__ float warp[8];
    const int nw = (blockDim.x + 31) / 32;
    if (threadIdx.x < 8) warp[threadIdx.x] = 0.f;
    __syncthreads();
    for (int h = 0; h < H; ++h) {
        float* p = xr + (size_t) h * D;
        float part = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) part = fmaf(p[d], p[d], part);
        part = warp_sum(part);
        if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = part;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.f;
            for (int i = 0; i < nw; ++i) t += warp[i];
            warp[0] = 1.0f / sqrtf(t / (float) D + eps);
        }
        __syncthreads();
        for (int d = threadIdx.x; d < D; d += blockDim.x) p[d] *= warp[0] * bf16f(w[d]);
        __syncthreads();
    }
}

// ---- the block's 2-tap dynamic conv ---------------------------------------------------------
// out[t][c] = sum_tau (bf16(base[c + E*tau + E*K*side]) + dyn[t][g + G*tau + G*K*side]) * in[t-tau][c]
// (+ add[t][c] when present); tau > t contributes nothing (the taps never cross the block).

__global__ void conv_block_kernel(const float* __restrict__ in, const float* __restrict__ dyn,
                                  const uint16_t* __restrict__ base, float* __restrict__ out,
                                  int E, int K, int G, int group, int side, const float* __restrict__ add) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const int g = c / group;
    const size_t toff = (size_t) t * (size_t) G * K * 2;
    float acc = 0.f;
#pragma unroll
    for (int tau = 0; tau < 2 && tau < K; ++tau) {
        if (tau > t) break;
        const float w = bf16f(base[(size_t) c + (size_t) E * tau + (size_t) E * K * side]) +
                        dyn[toff + g + G * tau + G * K * side];
        acc = fmaf(w, in[(size_t)(t - tau) * E + c], acc);
    }
    out[(size_t) t * E + c] = acc + (add ? add[(size_t) t * E + c] : 0.f);
}

// ---- rope (NeoX: pair (d, d + D/2)); the frequencies come from the host's table -------------

__device__ __forceinline__ void rope_pair(float* q, int d, int D, float pos, const float* freq) {
    const float ang = pos * freq[d];
    const float c = cosf(ang), s = sinf(ang);
    const float x0 = q[d], x1 = q[d + D / 2];
    q[d] = fmaf(x0, c, -x1 * s);
    q[d + D / 2] = fmaf(x1, c, x0 * s);
}

__global__ void rope_kernel(float* __restrict__ x, int H, int D, int pos0, const float* __restrict__ freq) {
    const int r = blockIdx.x, d = threadIdx.x;
    if (d >= D / 2) return;
    float* p = x + (size_t) r * H * D;
    for (int h = 0; h < H; ++h) rope_pair(p + (size_t) h * D, d, D, (float)(pos0 + r), freq);
}

__global__ void rope_at_kernel(float* __restrict__ x, const int* __restrict__ pos, int H, int D, const float* __restrict__ freq) {
    const int r = blockIdx.x, d = threadIdx.x;
    if (d >= D / 2) return;
    float* p = x + (size_t) r * H * D;
    for (int h = 0; h < H; ++h) rope_pair(p + (size_t) h * D, d, D, (float) pos[r], freq);
}

// ---- position-keyed row scatter ---------------------------------------------------------------

__global__ void scatter_rows_kernel(const float* __restrict__ src, const int* __restrict__ pos,
                                    float* __restrict__ dst, int rows, int D, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
    const int r = i / D;
    const int slot = ((pos[r] % cap) + cap) % cap;
    dst[(size_t) slot * D + (i % D)] = src[i];
}

// ---- block attention over the ring -----------------------------------------------------------
// scores are position-keyed like the ring: sc[((t * H + h) * cap) + (p % cap)].

constexpr int ATTN_CHUNK = 16;

// pass A: the scores; grid (KVH), block 256 (8 warps, warp t = block row)
__global__ void attn_scores_kernel(const float* __restrict__ q, const float* __restrict__ rk,
                                   float* __restrict__ sc, int B, int H, int KVH, int D, int cap,
                                   int p_lo, int p_hi) {
    const int g = blockIdx.x;
    __shared__ float ks[ATTN_CHUNK][128];
    const int t = threadIdx.x >> 5;
    if (t >= B) return;
    const int n_hp = H / KVH;
    const int h0 = g * n_hp;
    const float scale = rsqrtf((float) D);
    for (int p0 = p_lo + blockIdx.y * ATTN_CHUNK; p0 <= p_hi; p0 += gridDim.y * ATTN_CHUNK) {
        const int p1 = min(p0 + ATTN_CHUNK, p_hi + 1);
        const int n = p1 - p0;
        // the ring is [cap][KVH*D]: position slot first, then the kv head's slice
        for (int i = threadIdx.x; i < n * D; i += blockDim.x) {
            const int p = p0 + i / D, d = i % D;
            const int slot = ((p % cap) + cap) % cap;
            ks[i / D][d] = rk[(size_t) slot * (KVH * D) + (size_t) g * D + d];
        }
        __syncthreads();
        for (int pi = 0; pi < n; ++pi) {
            const int p = p0 + pi;
            const int sc_base = ((t * H + h0) * cap) + (((p % cap) + cap) % cap);
            const float* k = ks[pi];
            const float* qrow = q + (size_t)(t * H + h0) * D;
            for (int hh = 0; hh < n_hp; ++hh) {
                float acc = 0.f;
                for (int d = threadIdx.x & 31; d < D; d += 32) acc = fmaf(qrow[hh * D + d], k[d], acc);
                sc[sc_base + (size_t) hh * cap] = warp_sum(acc) * scale;
            }
        }
        __syncthreads();
    }
}

// pass B: per (t, h) online (max, sum of exp) over the window; grid (B*H), block 128
__global__ void attn_norm_kernel(const float* __restrict__ sc, float* __restrict__ ml,
                                 int H, int cap, int p_lo, int p_hi) {
    const int th = blockIdx.x;
    const float* s = sc + (size_t) th * cap;
    float m = -INFINITY, l = 0.f;
    for (int p = p_lo + threadIdx.x; p <= p_hi; p += blockDim.x) {
        const float v = s[((p % cap) + cap) % cap];
        const float mn = fmaxf(m, v);
        l = fmaf(l, __expf(m - mn), __expf(v - mn));
        m = mn;
    }
    const int lane = threadIdx.x & 31;
    // empty lanes carry (m = -inf, l = 0); -inf - -inf is a NaN, so the merges guard it
    for (int o = 16; o > 0; o >>= 1) {
        const float mo = __shfl_xor_sync(0xffffffffu, m, o);
        const float lo = __shfl_xor_sync(0xffffffffu, l, o);
        const float mn = fmaxf(m, mo);
        l = mn == -INFINITY ? 0.f : fmaf(l, __expf(m - mn), lo * __expf(mo - mn));
        m = mn;
    }
    __shared__ float sm[4], sl[4];
    if (lane == 0) { sm[threadIdx.x >> 5] = m; sl[threadIdx.x >> 5] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float M = -INFINITY, L = 0.f;
        for (int i = 0; i < 4; ++i) {
            const float mn = fmaxf(M, sm[i]);
            L = mn == -INFINITY ? 0.f : fmaf(L, __expf(M - mn), sl[i] * __expf(sm[i] - mn));
            M = mn;
        }
        ml[2 * (size_t) th] = M;
        ml[2 * (size_t) th + 1] = L;
    }
}

// pass C+D: the weighted value sums per kv head (shared acc), then the normalized output.
// grid (KVH), block 256, shared [B][n_hp][D].
__global__ void attn_av_kernel(const float* __restrict__ sc, const float* __restrict__ ml,
                               const float* __restrict__ rv, float* __restrict__ out,
                               int B, int H, int KVH, int D, int cap, int p_lo, int p_hi) {
    const int g = blockIdx.x;
    const int n_hp = H / KVH;
    extern __shared__ float acc[];                   // [B][n_hp][D]
    for (int i = threadIdx.x; i < B * n_hp * D; i += blockDim.x) acc[i] = 0.f;
    __syncthreads();
    const int h0 = g * n_hp;
    __shared__ float vs[128];
    for (int p = p_lo; p <= p_hi; ++p) {
        const int slot = ((p % cap) + cap) % cap;
        for (int d = threadIdx.x; d < D; d += blockDim.x) vs[d] = rv[(size_t) slot * (KVH * D) + (size_t) g * D + d];
        __syncthreads();
        // thread (dim d, half j): updates rows t of its half with all n_hp heads
        const int d = threadIdx.x % D, half = threadIdx.x / D;
        for (int t = half; t < B; t += 2) {
            const float* srow = sc + ((t * H + h0) * cap) + slot;
            float* arow = acc + ((size_t) t * n_hp) * D + d;
            for (int hh = 0; hh < n_hp; ++hh) {
                const float w = __expf(srow[(size_t) hh * cap] - ml[2 * (size_t)(t * H + h0 + hh)]);
                arow[hh * D] = fmaf(w, vs[d], arow[hh * D]);
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < B * n_hp * D; i += blockDim.x) {
        const int t = i / (n_hp * D), r = i % (n_hp * D), hh = r / D, d = r % D;
        const float l = ml[2 * (size_t)(t * H + h0 + hh) + 1];
        out[((size_t)(t * H + h0 + hh)) * D + d] = acc[i] / l;
    }
}

// ---- the graph-safe _pos trio: pos0/p_lo/p_hi derive from *pos0_dev (the pinned->device scalar
// the captured draft graph updates per round). Byte-for-byte the host-pos bodies otherwise.
__global__ void attn_scores_pos_kernel(const float* __restrict__ q, const float* __restrict__ rk,
                                       float* __restrict__ sc, int B, int H, int KVH, int D, int cap,
                                       const int* __restrict__ pos0_dev, int window) {
    const int pos0 = *pos0_dev;
    const int p_lo = max(0, pos0 - window + 1);
    const int p_hi = pos0 + B - 1;
    const int g = blockIdx.x;
    __shared__ float ks[ATTN_CHUNK][128];
    const int t = threadIdx.x >> 5;
    if (t >= B) return;
    const int n_hp = H / KVH;
    const int h0 = g * n_hp;
    const float scale = rsqrtf((float) D);
    for (int p0 = p_lo + blockIdx.y * ATTN_CHUNK; p0 <= p_hi; p0 += gridDim.y * ATTN_CHUNK) {
        const int p1 = min(p0 + ATTN_CHUNK, p_hi + 1);
        const int n = p1 - p0;
        for (int i = threadIdx.x; i < n * D; i += blockDim.x) {
            const int p = p0 + i / D, d = i % D;
            const int slot = ((p % cap) + cap) % cap;
            ks[i / D][d] = rk[(size_t) slot * (KVH * D) + (size_t) g * D + d];
        }
        __syncthreads();
        for (int pi = 0; pi < n; ++pi) {
            const int p = p0 + pi;
            const int sc_base = ((t * H + h0) * cap) + (((p % cap) + cap) % cap);
            const float* k = ks[pi];
            const float* qrow = q + (size_t)(t * H + h0) * D;
            for (int hh = 0; hh < n_hp; ++hh) {
                float acc = 0.f;
                for (int d = threadIdx.x & 31; d < D; d += 32) acc = fmaf(qrow[hh * D + d], k[d], acc);
                sc[sc_base + (size_t) hh * cap] = warp_sum(acc) * scale;
            }
        }
        __syncthreads();
    }
}

__global__ void attn_norm_pos_kernel(const float* __restrict__ sc, float* __restrict__ ml,
                                     int H, int cap, const int* __restrict__ pos0_dev, int window, int B) {
    const int pos0 = *pos0_dev;
    const int p_lo = max(0, pos0 - window + 1);
    const int p_hi = pos0 + B - 1;
    const int th = blockIdx.x;
    const float* s = sc + (size_t) th * cap;
    float m = -INFINITY, l = 0.f;
    for (int p = p_lo + threadIdx.x; p <= p_hi; p += blockDim.x) {
        const float v = s[((p % cap) + cap) % cap];
        const float mn = fmaxf(m, v);
        l = fmaf(l, __expf(m - mn), __expf(v - mn));
        m = mn;
    }
    const int lane = threadIdx.x & 31;
    for (int o = 16; o > 0; o >>= 1) {
        const float mo = __shfl_xor_sync(0xffffffffu, m, o);
        const float lo = __shfl_xor_sync(0xffffffffu, l, o);
        const float mn = fmaxf(m, mo);
        l = mn == -INFINITY ? 0.f : fmaf(l, __expf(m - mn), lo * __expf(mo - mn));
        m = mn;
    }
    __shared__ float sm[4], sl[4];
    if (lane == 0) { sm[threadIdx.x >> 5] = m; sl[threadIdx.x >> 5] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float M = -INFINITY, L = 0.f;
        for (int i = 0; i < 4; ++i) {
            const float mn = fmaxf(M, sm[i]);
            L = mn == -INFINITY ? 0.f : fmaf(L, __expf(M - mn), sl[i] * __expf(sm[i] - mn));
            M = mn;
        }
        ml[2 * (size_t) th] = M;
        ml[2 * (size_t) th + 1] = L;
    }
}

__global__ void attn_av_pos_kernel(const float* __restrict__ sc, const float* __restrict__ ml,
                                   const float* __restrict__ rv, float* __restrict__ out,
                                   int B, int H, int KVH, int D, int cap,
                                   const int* __restrict__ pos0_dev, int window) {
    const int pos0 = *pos0_dev;
    const int p_lo = max(0, pos0 - window + 1);
    const int p_hi = pos0 + B - 1;
    const int g = blockIdx.x;
    const int n_hp = H / KVH;
    extern __shared__ float acc[];                   // [B][n_hp][D]
    for (int i = threadIdx.x; i < B * n_hp * D; i += blockDim.x) acc[i] = 0.f;
    __syncthreads();
    const int h0 = g * n_hp;
    __shared__ float vs[128];
    for (int p = p_lo; p <= p_hi; ++p) {
        const int slot = ((p % cap) + cap) % cap;
        for (int d = threadIdx.x; d < D; d += blockDim.x) vs[d] = rv[(size_t) slot * (KVH * D) + (size_t) g * D + d];
        __syncthreads();
        const int d = threadIdx.x % D, half = threadIdx.x / D;
        for (int t = half; t < B; t += 2) {
            const float* srow = sc + ((t * H + h0) * cap) + slot;
            float* arow = acc + ((size_t) t * n_hp) * D + d;
            for (int hh = 0; hh < n_hp; ++hh) {
                const float w = __expf(srow[(size_t) hh * cap] - ml[2 * (size_t)(t * H + h0 + hh)]);
                arow[hh * D] = fmaf(w, vs[d], arow[hh * D]);
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < B * n_hp * D; i += blockDim.x) {
        const int t = i / (n_hp * D), r = i % (n_hp * D), hh = r / D, d = r % D;
        const float l = ml[2 * (size_t)(t * H + h0 + hh) + 1];
        out[((size_t)(t * H + h0 + hh)) * D + d] = acc[i] / l;
    }
}

// ---- silu(a) * b ------------------------------------------------------------------------------

__global__ void silu_mul_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = a[i];
    out[i] = v / (1.0f + __expf(-v)) * b[i];
}

// ---- exact 2-stage top-16 over K rows [K][stride], strictly clamped to [0, n_vocab) ----------
// one VRAM pass per row: each thread holds <= 8 logits in registers, 16 block-argmax rounds
// strip the winners (lower id wins ties). Stage 1: grid (n_blks, K); stage 2 reduces the
// n_blks*16 partials per row.

struct Top16Pair { float val; int32_t id; };

__device__ __forceinline__ bool top16_better(float va, int32_t ia, float vb, int32_t ib) {
    return strata::primitives::dflash2::better_cand(va, ia, vb, ib);
}

__device__ __forceinline__ Top16Pair block_argmax_256(float v, int32_t id) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, v,  o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (top16_better(ov, oi, v, id)) { v = ov; id = oi; }
    }
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = v; si[warp] = id; }
    __syncthreads();
    if (warp == 0) {
        float   wv = (lane < 8) ? sv[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? si[lane] : INT32_MAX;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, wv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (top16_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sv[0] = wv; si[0] = wi; }
    }
    __syncthreads();
    return Top16Pair{sv[0], si[0]};
}

__global__ __launch_bounds__(256) void topk16_stage1_kernel(const float* __restrict__ logits,
                                                            int ld_vocab, int n_vocab,
                                                            float* __restrict__ part_vals,
                                                            int32_t* __restrict__ part_ids) {
    const int row = blockIdx.y;
    const int stride = gridDim.x * 256;
    const float* lg = logits + (size_t) row * ld_vocab;
    float lv[8];
    int32_t li[8];
    int n_loc = 0;
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < n_vocab && n_loc < 8; idx += stride) {
        lv[n_loc] = lg[idx];
        li[n_loc] = idx;
        ++n_loc;
    }
    const size_t out_base = ((size_t) row * gridDim.x + blockIdx.x) * 16;
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n_loc && top16_better(lv[i], li[i], bv, bi)) { bv = lv[i]; bi = li[i]; }
        const Top16Pair win = block_argmax_256(bv, bi);
        if (threadIdx.x == 0) { part_vals[out_base + r] = win.val; part_ids[out_base + r] = win.id; }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n_loc && li[i] == win.id) lv[i] = -INFINITY;
    }
}

__global__ __launch_bounds__(256) void topk16_stage2_kernel(const float* __restrict__ part_vals,
                                                            const int32_t* __restrict__ part_ids,
                                                            int n_cand,
                                                            float* __restrict__ out_vals,
                                                            int32_t* __restrict__ out_ids) {
    const int row = blockIdx.y;
    const float* pv = part_vals + (size_t) row * n_cand;
    const int32_t* pi = part_ids + (size_t) row * n_cand;
    float lv[8];
    int32_t li[8];
    int n_loc = 0;
    for (int idx = threadIdx.x; idx < n_cand && n_loc < 8; idx += 256) {
        lv[n_loc] = pv[idx];
        li[n_loc] = pi[idx];
        ++n_loc;
    }
    const size_t out_base = (size_t) row * 16;
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n_loc && top16_better(lv[i], li[i], bv, bi)) { bv = lv[i]; bi = li[i]; }
        const Top16Pair win = block_argmax_256(bv, bi);
        if (threadIdx.x == 0) { out_vals[out_base + r] = win.val; out_ids[out_base + r] = win.id; }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n_loc && li[i] == win.id) lv[i] = -INFINITY;
    }
}

}  // namespace

// ---- launchers ---------------------------------------------------------------------------------

void gemv_bf16(const uint16_t* w, const float* x, float* y, int N, int K, int rows, cudaStream_t s) {
    dim3 grid((N + GEMV_TILE - 1) / GEMV_TILE, rows);
    gemv_bf16_kernel<<<grid, 256, 0, s>>>(w, x, y, N, K, rows);
}

void rms_bf16w(const float* x, const uint16_t* w, float* out, int rows, int E, float eps, cudaStream_t s) {
    rms_bf16w_kernel<<<rows, 256, 0, s>>>(x, w, out, E, eps);
}

void rms_f32w(const float* x, const float* w, float* out, int rows, int E, float eps, cudaStream_t s) {
    rms_f32w_kernel<<<rows, 256, 0, s>>>(x, w, out, E, eps);
}

void rms_heads(float* x, const uint16_t* w, int rows, int H, int D, float eps, cudaStream_t s) {
    rms_heads_kernel<<<rows, 128, 0, s>>>(x, w, H, D, eps);
}

void conv_block(const float* in, const float* dyn, const uint16_t* base, float* out,
                int rows, int E, int kernel, int groups, int group, int side, const float* add,
                cudaStream_t s) {
    dim3 grid((E + 255) / 256, rows);
    conv_block_kernel<<<grid, 256, 0, s>>>(in, dyn, base, out, E, kernel, groups, group, side, add);
}

void rope_rows(float* x, int rows, int H, int D, int pos0, const float* freq, cudaStream_t s) {
    rope_kernel<<<rows, D / 2, 0, s>>>(x, H, D, pos0, freq);
}

void rope_rows_at(float* x, const int* pos, int rows, int H, int D, const float* freq, cudaStream_t s) {
    rope_at_kernel<<<rows, D / 2, 0, s>>>(x, pos, H, D, freq);
}

void scatter_rows(const float* src, const int* pos, float* dst, int rows, int D, int cap, cudaStream_t s) {
    scatter_rows_kernel<<<(rows * D + 255) / 256, 256, 0, s>>>(src, pos, dst, rows, D, cap);
}

void block_attn(const float* q, const float* ring_k, const float* ring_v, float* scores, float* ml,
                float* out, int B, int H, int KVH, int D, int cap, int pos0, int p_lo, cudaStream_t s) {
    const int p_hi = pos0 + B - 1;
    attn_scores_kernel<<<dim3(KVH, (p_hi - p_lo + ATTN_CHUNK) / ATTN_CHUNK), 256, 0, s>>>(
        q, ring_k, scores, B, H, KVH, D, cap, p_lo, p_hi);
    attn_norm_kernel<<<B * H, 128, 0, s>>>(scores, ml, H, cap, p_lo, p_hi);
    const int n_hp = H / KVH;
    attn_av_kernel<<<KVH, 256, (size_t) B * n_hp * D * 4, s>>>(
        scores, ml, ring_v, out, B, H, KVH, D, cap, p_lo, p_hi);
}

/// The graph-captured form: the window derives from *pos0_dev (the pinned scalar cell the
/// wrapper updates per round). Scores grid FIXED (KVH, 16) - 16 chunks x ATTN_CHUNK covers the
/// full window, saturating the 60 CUs regardless of pos0.
void block_attn_pos(const float* q, const float* ring_k, const float* ring_v, float* scores, float* ml,
                    float* out, int B, int H, int KVH, int D, int cap,
                    const int* pos0_dev, int window, cudaStream_t s) {
    attn_scores_pos_kernel<<<dim3(KVH, 16), 256, 0, s>>>(q, ring_k, scores, B, H, KVH, D, cap, pos0_dev, window);
    attn_norm_pos_kernel<<<B * H, 128, 0, s>>>(scores, ml, H, cap, pos0_dev, window, B);
    const int n_hp = H / KVH;
    attn_av_pos_kernel<<<KVH, 256, (size_t) B * n_hp * D * 4, s>>>(
        scores, ml, ring_v, out, B, H, KVH, D, cap, pos0_dev, window);
}

void silu_mul(const float* a, const float* b, float* out, int rows, int N, cudaStream_t s) {
    silu_mul_kernel<<<((size_t) rows * N + 255) / 256, 256, 0, s>>>(a, b, out, rows * N);
}

void topk16(const float* x, float* part_vals, int32_t* part_ids, int* cand, float* unary,
            int rows, int stride, int n_vocab, int top_k, cudaStream_t s) {
    const int n_blks = (n_vocab + 256 * 8 - 1) / (256 * 8);   // 98 for the 200058 vocab
    topk16_stage1_kernel<<<dim3((unsigned) n_blks, (unsigned) rows), 256, 0, s>>>(
        x, stride, n_vocab, part_vals, part_ids);
    topk16_stage2_kernel<<<dim3(1, (unsigned) rows), 256, 0, s>>>(
        part_vals, part_ids, n_blks * top_k, unary, cand);
}

}  // namespace df2k
}  // namespace strata::inkling2
