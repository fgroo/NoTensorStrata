// src/kernels/cuda/inkling2_attn.cu - see include/strata/kernels/inkling2_attn.hpp.
//
// M2a decode path per docs/qwen38-rdna2/m2-paged-kv-soa.md: split-K two-zone scorer over paged Q8 KV,
// final reduce applies sink once and the fused output gate. Built for gfx1030 (Wave32, dp4a via
// STRATA_DP4A -> v_dot4c_i32_i8); no FP8/FP4 hardware assumed anywhere.
#include "strata/kernels/inkling2_attn.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Split-K scorer: one Wave32 per (q_head, split). Walks this split's token range in page strides;
// zone 1 (no bias) / zone 2 (rel bias on the fly). Partials out: m, l, acc[128] per (head, split).
template <bool BIAS_ROW>
__device__ __forceinline__ void ink2_splitk_core(
    const float*   __restrict__ q_f32,         // this visit's [24][128]: the clipped (and tau-scaled) query, in float
    const uint16_t* __restrict__ rel_table,    // this visit's [16][1024] fp16
    const float*   __restrict__ s_r,           // this visit's [24][16]
    const float*   __restrict__ bias_row,      // BIAS_ROW: this visit's [24][1024] = s_r[h] . rel_table[:, dist]
    const KvPageQ8SoA* const* __restrict__ kv_page_ptrs,
    float* __restrict__ parts_m,               // this visit's [24][splits]
    float* __restrict__ parts_l,               // [24][splits]
    float* __restrict__ parts_acc,             // [24][splits][128]
    const int q_pos, const int kv_len, const int splits, const int is_swa,
    const int h, const int split) {
    const int lane = threadIdx.x, blk = lane >> 3;
    const int kv_h = h / 3;                    // GQA 3:1

    const int j_end   = min(kv_len, q_pos + 1);
    const int j_start = is_swa ? max(0, q_pos - (INK2_NEAR_WINDOW - 1)) : 0;
    const int near_start = max(j_start, j_end - INK2_NEAR_WINDOW);   // first zone-2 token (global)

    const int total = j_end - j_start;
    const int s0 = j_start + (int)(((long long)total * split) / splits);
    const int s1 = j_start + (int)(((long long)total * (split + 1)) / splits);

    // rel_table is read straight from global (L2-hot, 16 lanes x 2 B = one 32 B segment per
    // token, zone 2 is <= 1024 tokens): a __shared__ copy would cost 32 KiB of LDS on EVERY
    // workgroup - static shared is allocated unconditionally - capping the CU at 2 workgroups
    // and serializing the split grid in 3+ batches (measured: the whole decode plateau).
    const int z1_end = min(near_start, s1);
    const int z2_start = max(near_start, s0), z2_end = s1;

    // the query stays in float: a Q8_0 query (the first form's dp4a path) moved one token's final
    // state by 59% against the float64 reference - the L2 clip makes the scores large, so the
    // 1/254 relative quantization error of q is worth ~1% of every visit's attention output, and
    // the router's near ties amplify that through the 48 visits. K stays Q8_0 as the cache holds it.
    const float qf[4] = {q_f32[(size_t)h * 128 + lane * 4 + 0], q_f32[(size_t)h * 128 + lane * 4 + 1],
                         q_f32[(size_t)h * 128 + lane * 4 + 2], q_f32[(size_t)h * 128 + lane * 4 + 3]};

    float m = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // M2d tempo form: 4-token micro tiles, software-pipelined: a tile's K and V words, scales and bias
    // load into registers one tile ahead, so the loads of tile t+1 travel while tile t computes (the
    // first form issued a tile's loads and then waited for them: one load latency per tile). The tile's
    // arithmetic is the earlier form's.
    struct Tile { int32_t kw[4], vw[4]; float kd[4], vd[4]; };
    auto fetch = [&](const KvPageQ8SoA* page, int t, int u_cnt, Tile& x) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            x.kw[u] = 0; x.vw[u] = 0; x.kd[u] = 0.f; x.vd[u] = 0.f;
            if (u < u_cnt) {
                x.kw[u] = page->k_qs[kv_h][t + u][lane];
                x.vw[u] = page->v_qs[kv_h][t + u][lane];
                x.kd[u] = __half2float(__ushort_as_half(page->k_d[kv_h][t + u][blk]));
                x.vd[u] = __half2float(__ushort_as_half(page->v_d[kv_h][t + u][blk]));
            }
        }
    };
    auto compute = [&](const Tile& x, int u_cnt, const float* rb) {
        // the tile's four scores: local parts first, then the four xor trees step by step together - each step
        // issues four independent shuffles instead of one dependent chain a token (the same adds in the same
        // order per token: bitwise the earlier form)
        float sc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u < u_cnt) {
                float s = qf[0] * (float)(int8_t)(x.kw[u] & 0xff) + qf[1] * (float)(int8_t)((x.kw[u] >> 8) & 0xff)
                        + qf[2] * (float)(int8_t)((x.kw[u] >> 16) & 0xff) + qf[3] * (float)(int8_t)((x.kw[u] >> 24) & 0xff);
                sc[u] = s * x.kd[u];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float t[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) t[u] = __shfl_xor_sync(0xffffffffu, sc[u], o);
#pragma unroll
            for (int u = 0; u < 4; ++u) if (u < u_cnt) sc[u] += t[u];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) if (u < u_cnt) sc[u] += rb[u];
        const float m_blk = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        float pu[4] = {0.f, 0.f, 0.f, 0.f};
        if (m_blk > -INFINITY) {
            const float m_new = fmaxf(m, m_blk);
            const float alpha = (m > -INFINITY) ? expf(m - m_new) : 0.0f;
            l *= alpha; acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                pu[u] = (sc[u] > -INFINITY) ? expf(sc[u] - m_new) : 0.0f;
                l += pu[u];
            }
            m = m_new;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u < u_cnt) {
                const float pv = pu[u] * x.vd[u];
                acc0 = fmaf(pv, (float)(int8_t)(x.vw[u] & 0xff), acc0);
                acc1 = fmaf(pv, (float)(int8_t)((x.vw[u] >> 8) & 0xff), acc1);
                acc2 = fmaf(pv, (float)(int8_t)((x.vw[u] >> 16) & 0xff), acc2);
                acc3 = fmaf(pv, (float)(int8_t)((x.vw[u] >> 24) & 0xff), acc3);
            }
        }
    };
    // a tile's bias: the precomputed row (one uniform load a token) or the in-kernel 16-lane mix
    auto bias = [&](bool with_bias, const float* bias_row_, int base_pos, int t, int u_cnt, float* rb) {
#pragma unroll
        for (int u = 0; u < 4; ++u) rb[u] = 0.f;
        if (!with_bias) return;
        if (BIAS_ROW) {
#pragma unroll
            for (int u = 0; u < 4; ++u) if (u < u_cnt) rb[u] = bias_row_[h * 1024 + (q_pos - (base_pos + t + u))];
        } else {
            // per-token dist: each u has its own (uniform) distance; the row mix over the
            // 16 rel lanes is reduced across the full wave (spec deviation 16..1, see header)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < u_cnt) {
                    float rbu = (lane < 16)
                        ? s_r[h * 16 + lane] * __half2float(__ushort_as_half(rel_table[lane * 1024 + (q_pos - (base_pos + t + u))]))
                        : 0.0f;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) rbu += __shfl_xor_sync(0xffffffffu, rbu, o);
                    rb[u] = rbu;
                }
            }
        }
    };
    auto run_range = [&](int r0, int r1, bool with_bias) {
        if (r0 >= r1) return;
        const int p_start = r0 >> 6, p_end = (r1 - 1) >> 6;
        for (int p = p_start; p <= p_end; ++p) {
            const KvPageQ8SoA* page = kv_page_ptrs[is_swa ? (p & (INK2_SWA_PAGES - 1)) : p];
            const int t0 = (p == p_start) ? (r0 & 63) : 0;
            const int t1 = (p == p_end) ? (((r1 - 1) & 63) + 1) : 64;
            const int base_pos = p << 6;
            Tile cur, nxt;
            float rb[4], rb_next[4];
            int cur_cnt = 0;
            for (int t = t0; t < t1; t += 4) {
                const int u_cnt = min(4, t1 - t);
                if (t == t0) {   // the first tile of the page loads here; the loop keeps one tile ahead
                    fetch(page, t, u_cnt, cur);
                    bias(with_bias, bias_row, base_pos, t, u_cnt, rb);
                    cur_cnt = u_cnt;
                }
                const int tn = t + 4;
                const int n_cnt = (tn < t1) ? min(4, t1 - tn) : 0;
                if (n_cnt) {
                    fetch(page, tn, n_cnt, nxt);
                    bias(with_bias, bias_row, base_pos, tn, n_cnt, rb_next);
                }
                compute(cur, cur_cnt, rb);
                cur = nxt;
#pragma unroll
                for (int u = 0; u < 4; ++u) rb[u] = rb_next[u];
                cur_cnt = n_cnt;
            }
        }
    };
    run_range(s0, z1_end, false);     // zone 1: pure dp4a, no bias reads (empty for SWA)
    run_range(z2_start, z2_end, true); // zone 2: rel bias on the fly

    parts_m[h * splits + split] = m;
    parts_l[h * splits + split] = l;
    float* acc = parts_acc + ((size_t)h * splits + split) * 128;
    acc[lane * 4 + 0] = acc0;
    acc[lane * 4 + 1] = acc1;
    acc[lane * 4 + 2] = acc2;
    acc[lane * 4 + 3] = acc3;
}

// The decode scorer: one Wave32 per (kv_head, split), and the wave's two halves (lanes 0-15, 16-31) are
// independent sub-ranges of the split - one token at a time each, a lane holding 8 dims (two K words, two V
// words, the block scale), so a score is an 8-FMA local dot and a 4-step tree inside the half. The three query
// heads that share the KV head (GQA 3:1) take every K/V read once and keep their own online-softmax partial in
// registers; the halves merge by shuffle in the epilogue, so a (head, split) writes ONE partial row.
// (A 4-token x 8-lane form kept 48 query + 48 accumulator floats a lane, spilled 220 VGPRs and ran slower.)
template <bool BIAS_ROW>
__device__ __forceinline__ void ink2_splitk_core_gqa(
    const float*   __restrict__ q_f32,         // this visit's [24][128]: the clipped (and tau-scaled) query, in float
    const uint16_t* __restrict__ rel_table,    // this visit's [16][1024] fp16
    const float*   __restrict__ s_r,           // this visit's [24][16]
    const float*   __restrict__ bias_row,      // BIAS_ROW: this visit's [24][1024] = s_r[h] . rel_table[:, dist]
    const KvPageQ8SoA* const* __restrict__ kv_page_ptrs,
    float* __restrict__ parts_m,               // [24][splits] (the rows launch slices per token: [T][24][splits])
    float* __restrict__ parts_l,               // [24][splits]
    float* __restrict__ parts_acc,             // [24][splits][128]
    const int q_pos, const int kv_len, const int splits, const int is_swa,
    const int kv_h, const int split, const int row_t) {
    const int lane = threadIdx.x, g = lane >> 4, l = lane & 15;   // half g, lane l: dims 8l..8l+7
    const int h0 = kv_h * 3;                  // GQA 3:1: query heads h0, h0+1, h0+2 share kv_h
    const float* qf32_t = q_f32 + (size_t)row_t * 24 * 128;      // the single-token launches pass t = 0: same addresses
    const float* bias_t = bias_row + (size_t)row_t * 24 * 1024;
    float* pm_t = parts_m + (size_t)row_t * 24 * splits;
    float* pl_t = parts_l + (size_t)row_t * 24 * splits;
    float* pa_t = parts_acc + (size_t)row_t * 24 * splits * 128;
    const int qp = q_pos + row_t;

    const int j_end   = min(kv_len, qp + 1);
    const int j_start = is_swa ? max(0, qp - (INK2_NEAR_WINDOW - 1)) : 0;
    const int near_start = max(j_start, j_end - INK2_NEAR_WINDOW);   // first zone-2 token (global)

    const int total = j_end - j_start;
    const int s0 = j_start + (int)(((long long)total * split) / splits);
    const int s1 = j_start + (int)(((long long)total * (split + 1)) / splits);
    // this half's sub-range [a, b): zone 1 (no bias) is a..min(b, near_start), zone 2 (rel bias) the rest
    const int len = s1 - s0;
    const int a = s0 + (int)(((long long)len * g) / 2);
    const int b = s0 + (int)(((long long)len * (g + 1)) / 2);

    float qf[3][8];
#pragma unroll
    for (int q = 0; q < 3; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) qf[q][i] = qf32_t[(size_t)(h0 + q) * 128 + l * 8 + i];
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, lsum[3] = {0.f, 0.f, 0.f}, acc[3][8];
#pragma unroll
    for (int q = 0; q < 3; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[q][i] = 0.f;

    auto run = [&]<bool WITH_BIAS>(int r0, int r1) {
        for (int t = r0; t < r1; ++t) {
            const KvPageQ8SoA* page = kv_page_ptrs[is_swa ? ((t >> 6) & (INK2_SWA_PAGES - 1)) : (t >> 6)];
            const int ti = t & 63;
            const int32_t kw[2] = {page->k_qs[kv_h][ti][l * 2], page->k_qs[kv_h][ti][l * 2 + 1]};
            const int32_t vw[2] = {page->v_qs[kv_h][ti][l * 2], page->v_qs[kv_h][ti][l * 2 + 1]};
            // a Q8_0 block is 32 dims = 4 lanes
            const float kd = __half2float(__ushort_as_half(page->k_d[kv_h][ti][l >> 2]));
            const float vd = __half2float(__ushort_as_half(page->v_d[kv_h][ti][l >> 2]));
            float kf[8], vf[8];
#pragma unroll
            for (int w = 0; w < 2; ++w)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kf[w * 4 + i] = (float)(int8_t)((kw[w] >> (8 * i)) & 0xff);
                    vf[w * 4 + i] = (float)(int8_t)((vw[w] >> (8 * i)) & 0xff);
                }
            const int dist = qp - t;
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                float sc = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) sc += qf[q][i] * kf[i];
                sc *= kd;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
                if (WITH_BIAS) {
                    if (BIAS_ROW) {
                        sc += bias_t[(h0 + q) * 1024 + dist];
                    } else {   // the tests' path: the 16 rel rows, one a lane
                        float rb = s_r[(h0 + q) * 16 + l] * __half2float(__ushort_as_half(rel_table[(size_t)l * 1024 + dist]));
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) rb += __shfl_xor_sync(0xffffffffu, rb, o);
                        sc += rb;
                    }
                }
                const float m_new = fmaxf(m[q], sc);
                const float alpha = (m[q] > -INFINITY) ? expf(m[q] - m_new) : 0.0f;
                const float pu = expf(sc - m_new);
                lsum[q] = lsum[q] * alpha + pu;
                const float pv = pu * vd;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[q][i] = acc[q][i] * alpha + pv * vf[i];
                m[q] = m_new;
            }
        }
    };
    run.template operator()<false>(a, min(b, near_start));   // zone 1: no bias (empty for SWA)
    run.template operator()<true>(max(a, near_start), b);    // zone 2: rel bias

    // the halves merge by shuffle and half 0 writes the split's one row. Every lane takes part in the
    // exchanges (a shuffle reads its source lane's live value; an inactive source is undefined), so each
    // half reads the other's and half 1 drops the result.
    const int src = lane ^ 16;
#pragma unroll
    for (int q = 0; q < 3; ++q) {
        const float mo = __shfl_sync(0xffffffffu, m[q], src);
        const float lo = __shfl_sync(0xffffffffu, lsum[q], src);
        const float mm = fmaxf(m[q], mo);
        const float w0 = (m[q] > -INFINITY) ? expf(m[q] - mm) : 0.0f;
        const float w1 = (mo > -INFINITY) ? expf(mo - mm) : 0.0f;
        const float l_merged = lsum[q] * w0 + lo * w1;
        float merged[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            merged[i] = acc[q][i] * w0 + __shfl_sync(0xffffffffu, acc[q][i], src) * w1;
        if (g == 0) {
            const size_t row = (size_t)(h0 + q) * splits + split;
            if (l == 0) { pm_t[row] = mm; pl_t[row] = l_merged; }
            float* out = pa_t + row * 128 + l * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = merged[i];
        }
    }
}

// The visit's rel-bias row: bias_row[h][dist] = sum over the 16 rel rows of s_r[h][r] * rel_table[r][dist]
// (the scorer's in-kernel 16-lane mix, precomputed once per visit - 24 x 1024 values).
__global__ void inkling2_rel_bias_row_kernel(const uint16_t* __restrict__ rel_table, const float* __restrict__ s_r,
                                             float* __restrict__ bias_row) {
    const int h = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 16; ++r) acc = fmaf(s_r[h * 16 + r], __half2float(__ushort_as_half(rel_table[r * 1024 + d])), acc);
    bias_row[h * 1024 + d] = acc;
}

// The decode split-K launch: grid (kv heads, splits); the three query heads of a KV head in one wave.
// blockIdx.z is the verify-rows token index (0 for the single-token launches' grid).
__global__ void inkling2_attn_splitk_gqa(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ rel_table, const float* __restrict__ s_r,
    const KvPageQ8SoA* const* __restrict__ kv_page_ptrs,
    float* __restrict__ parts_m, float* __restrict__ parts_l, float* __restrict__ parts_acc,
    const int q_pos, const int kv_len, const int splits, const int is_swa,
    const int* __restrict__ posp, const float* __restrict__ bias_row) {
    const int qp = posp ? *posp : q_pos;
    const int kl = posp ? qp + gridDim.z : kv_len;
    if (bias_row) ink2_splitk_core_gqa<true>(q_f32, rel_table, s_r, bias_row, kv_page_ptrs, parts_m, parts_l, parts_acc, qp, kl, splits, is_swa, blockIdx.x, blockIdx.y, blockIdx.z);
    else ink2_splitk_core_gqa<false>(q_f32, rel_table, s_r, nullptr, kv_page_ptrs, parts_m, parts_l, parts_acc, qp, kl, splits, is_swa, blockIdx.x, blockIdx.y, blockIdx.z);
}

// All 48 visits in ONE launch: grid (24 heads, splits, 48 visits). Per-visit pointer tables and
// inputs are offset by blockIdx.z; the parts scratch is [48][24][splits](-acc), so the final
// reduce runs batched too (one launch for 48*24 heads).
__global__ void inkling2_attn_splitk_visits(
    const float*   __restrict__ vq_f32,        // [48][24][128]
    const uint16_t* __restrict__ vrel,         // [48][16][1024]
    const float*   __restrict__ vsr,           // [48][24][16]
    const KvPageQ8SoA* const* const* __restrict__ visit_tables,   // [48]
    float* __restrict__ parts_m,               // [48][24][splits]
    float* __restrict__ parts_l,               // [48][24][splits]
    float* __restrict__ parts_acc,             // [48][24][splits][128]
    const int q_pos, const int kv_len, const int splits) {
    const int v = blockIdx.z;
    const bool full = inkling2_visit_is_full(v);
    ink2_splitk_core<false>(vq_f32 + (size_t)v * 24 * 128,
                     vrel + (size_t)v * 16 * 1024, vsr + (size_t)v * 24 * 16, nullptr,
                     visit_tables[v],
                     parts_m + (size_t)v * 24 * splits, parts_l + (size_t)v * 24 * splits,
                     parts_acc + (size_t)v * 24 * splits * 128,
                     q_pos, kv_len, splits, full ? 0 : 1, blockIdx.x, blockIdx.y);
}

// Final reduce: merge split partials, apply sink ONCE and the fused output gate.
// Final reduce over all visits in one launch: blockIdx.x = v*24 + h.
__global__ void inkling2_attn_final_visits(
    const float* __restrict__ parts_m, const float* __restrict__ parts_l,
    const float* __restrict__ parts_acc, const float* __restrict__ vsink,   // [48][24]
    const uint16_t* __restrict__ vgate,                                     // [48][24][128]
    uint16_t* __restrict__ attn_out,                                        // [48][24][128]
    const int splits) {
    const int hh = blockIdx.x, lane = threadIdx.x;
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, parts_m[hh * splits + s]);
    float l = 0.0f, a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < splits; ++s) {
        const float ms = parts_m[hh * splits + s];
        const float w = (ms > -INFINITY) ? expf(ms - m) : 0.0f;
        l += parts_l[hh * splits + s] * w;
        const float* acc = parts_acc + (size_t)hh * splits * 128 + s * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] += acc[i] * w;
    }
    const float lse = (l > 0.0f) ? m + logf(l) : -INFINITY;
    const float sink_scale = 1.0f / (1.0f + expf(vsink[hh] - lse));
    const float inv_l_sink = (l > 0.0f) ? sink_scale / l : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = 1.0f / (1.0f + expf(-__half2float(__ushort_as_half(vgate[hh * 128 + lane * 4 + i]))));
        attn_out[hh * 128 + lane * 4 + i] = __half_as_ushort(__float2half(a[i] * inv_l_sink * g));
    }
}

// GATE_F32: the gate arrives as the projection's f32 row and takes its f16 rounding here (the value the
// separate f32_to_f16 launch stored), so the chain saves that launch.
// A thread a dim (128 a head): the partial rows are read coalesced, 512 B a row.
template <bool GATE_F32>
__global__ void __launch_bounds__(128) inkling2_attn_final(
    const float* __restrict__ parts_m, const float* __restrict__ parts_l,
    const float* __restrict__ parts_acc, const float* __restrict__ sink_in,
    const void* __restrict__ gate_in, uint16_t* __restrict__ attn_out,
    const int splits) {
    const int h = blockIdx.x, lane = threadIdx.x;
    const float* pm = parts_m + (size_t)h * splits;
    const float* pl = parts_l + (size_t)h * splits;
    const float* pa = parts_acc + ((size_t)h * splits) * 128 + lane;
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, pm[s]);
    float l = 0.0f, a = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ms = pm[s];
        const float w = (ms > -INFINITY) ? expf(ms - m) : 0.0f;
        l += pl[s] * w;
        a += pa[(size_t)s * 128] * w;
    }
    const float lse = (l > 0.0f) ? m + logf(l) : -INFINITY;
    const float sink_scale = 1.0f / (1.0f + expf(sink_in[h] - lse));
    const float inv_l_sink = (l > 0.0f) ? sink_scale / l : 0.0f;
    const int gi = h * 128 + lane;
    __half gf;
    if (GATE_F32) gf = __float2half_rn(static_cast<const float*>(gate_in)[gi]);
    else gf = __ushort_as_half(static_cast<const uint16_t*>(gate_in)[gi]);
    const float g = 1.0f / (1.0f + expf(-__half2float(gf)));
    attn_out[gi] = __half_as_ushort(__float2half(a * inv_l_sink * g));
}

// KV writer: one Wave32 per kv_head, lane = one int32 word (4 dims) of the token row.
// Q8_0 per 32-dim block: scale = fp16(amax/127), code = clamp(rint(x/scale), -127, 127).
__global__ void inkling2_kv_write_visits(
    const KvPageQ8SoA* const* const* __restrict__ visit_tables,  // [48]
    const float* __restrict__ k_cur, const float* __restrict__ v_cur,
    const int pos) {
    const int v = blockIdx.x, kv_h = blockIdx.y, lane = threadIdx.x;
    const bool is_swa = !inkling2_visit_is_full(v);
    KvPageQ8SoA* const* table = const_cast<KvPageQ8SoA* const*>(visit_tables[v]);
    const int p_idx = is_swa ? ((pos >> 6) & (INK2_SWA_PAGES - 1)) : (pos >> 6);
    const int t_idx = pos & 63;
    KvPageQ8SoA* page = table[p_idx];
    // same write_side as the single-visit writer (kept in sync below by construction)
    auto write_side = [&](const float* cur, int32_t (*qs)[64][32], uint16_t (*dscale)[64][4]) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = cur[kv_h * 128 + lane * 4 + i];
        float am4 = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        float ab = am4;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ab = fmaxf(ab, __shfl_xor_sync(0xffffffffu, ab, o));
        const float sc_f = ab > 0.0f ? ab / 127.0f : 0.0f;
        const __half sc_h = __float2half(sc_f);
        const float sc = __half2float(sc_h);
        int32_t w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int code = sc > 0.0f ? (int)fminf(127.0f, fmaxf(-127.0f, rintf(x[i] / sc))) : 0;
            w |= (int32_t)(uint32_t)(uint8_t)code << (8 * i);
        }
        qs[kv_h][t_idx][lane] = w;
        if ((lane & 7) == 0) dscale[kv_h][t_idx][lane >> 3] = __half_as_ushort(sc_h);
    };
    write_side(k_cur, page->k_qs, page->k_d);
    write_side(v_cur, page->v_qs, page->v_d);
}

__global__ void inkling2_kv_write_kernel(
    KvPageQ8SoA* const* __restrict__ kv_page_ptrs, const float* __restrict__ k_cur,
    const float* __restrict__ v_cur, const int pos, const int is_swa) {
    const int kv_h = blockIdx.x, lane = threadIdx.x;      // lane covers dims [lane*4, lane*4+4)
    const int p_idx = is_swa ? ((pos >> 6) & (INK2_SWA_PAGES - 1)) : (pos >> 6);
    const int t_idx = pos & 63;
    KvPageQ8SoA* page = kv_page_ptrs[p_idx];

    auto write_side = [&](const float* cur, int32_t (*qs)[64][32], uint16_t (*dscale)[64][4]) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = cur[kv_h * 128 + lane * 4 + i];
        float am4 = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        // block amax over the 8 lanes of this 32-dim block (xor 4/2/1 stays inside the group)
        float ab = am4;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ab = fmaxf(ab, __shfl_xor_sync(0xffffffffu, ab, o));
        const float sc_f = ab > 0.0f ? ab / 127.0f : 0.0f;
        const __half sc_h = __float2half(sc_f);           // the stored fp16 scale
        const float sc = __half2float(sc_h);              // quantize by the rounded scale (host mirrors)
        int32_t w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int code = sc > 0.0f ? (int)fminf(127.0f, fmaxf(-127.0f, rintf(x[i] / sc))) : 0;
            w |= (int32_t)(uint32_t)(uint8_t)code << (8 * i);
        }
        qs[kv_h][t_idx][lane] = w;
        if ((lane & 7) == 0) dscale[kv_h][t_idx][lane >> 3] = __half_as_ushort(sc_h);
    };
    write_side(k_cur, page->k_qs, page->k_d);
    write_side(v_cur, page->v_qs, page->v_d);
}

// Paged FA2 prefill (m2-prefill-fa2-paged.md, transcribed; shfl_sync + fp16 storage adapted).
template <bool BIAS_F32>
__global__ __launch_bounds__(256, 2) void inkling2_prefill_attn_kernel(
    const float* __restrict__ q_f32,           // [S_q][24][128]
    const uint16_t* __restrict__ profiles,     // [S_q][24][1024] fp16 (R @ rel_table)
    const float* __restrict__ sink_in,         // [S_q][24]
    const uint16_t* __restrict__ gate_in,      // [S_q][24][128] fp16
    const KvPageQ8SoA* const* __restrict__ kv_page_ptrs,
    uint16_t* __restrict__ attn_out,           // [S_q][24][128] fp16
    const int past_len, const int S_q, const int is_swa) {
    constexpr int BR = 32, QPW = 4, BC = 64;
    const int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, blk = lane >> 3;
    const int q_h = blockIdx.x, kv_h = q_h / 3;
    const int q_base = blockIdx.y * BR, q_wave0 = q_base + wave_id * QPW;

    float qf[QPW][4]; int q_pos[QPW]; bool q_valid[QPW];
    float m[QPW], l[QPW], acc[QPW][4];
#pragma unroll
    for (int r = 0; r < QPW; ++r) {
        const int ql = q_wave0 + r;
        q_valid[r] = (ql < S_q); q_pos[r] = past_len + ql;
        m[r] = -INFINITY; l[r] = 0.0f;
        acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
        const int q_blk = lane >> 3;   // (void)blk below: the scale index belonged to the Q8 query
        (void)q_blk;
#pragma unroll
        for (int u2 = 0; u2 < 4; ++u2)
            qf[r][u2] = q_valid[r] ? q_f32[((size_t)ql * 24 + q_h) * 128 + lane * 4 + u2] : 0.0f;
    }

    __shared__ int32_t s_k_qs[BC][32];
    __shared__ int32_t s_v_qs[BC][32];
    __shared__ float s_k_d[BC][4];
    __shared__ float s_v_d[BC][4];

    const int q_pos_min = past_len + q_base;
    const int q_pos_max = past_len + min(S_q, q_base + BR) - 1;
    const int j_min = is_swa ? max(0, q_pos_min - (INK2_NEAR_WINDOW - 1)) : 0;
    const int p_start = j_min >> 6, p_end = q_pos_max >> 6;

    for (int p = p_start; p <= p_end; ++p) {
        const KvPageQ8SoA* page = kv_page_ptrs[is_swa ? (p & (INK2_SWA_PAGES - 1)) : p];
        const uint4* g_k4 = reinterpret_cast<const uint4*>(page->k_qs[kv_h]);
        const uint4* g_v4 = reinterpret_cast<const uint4*>(page->v_qs[kv_h]);
        uint4* s_k4 = reinterpret_cast<uint4*>(s_k_qs);
        uint4* s_v4 = reinterpret_cast<uint4*>(s_v_qs);
        s_k4[tid] = g_k4[tid]; s_k4[tid + 256] = g_k4[tid + 256];
        s_v4[tid] = g_v4[tid]; s_v4[tid + 256] = g_v4[tid + 256];
        const int st = tid >> 2, sb = tid & 3;
        s_k_d[st][sb] = __half2float(__ushort_as_half(page->k_d[kv_h][st][sb]));
        s_v_d[st][sb] = __half2float(__ushort_as_half(page->v_d[kv_h][st][sb]));
        __syncthreads();

        const int p_pos0 = p << 6, p_pos1 = p_pos0 + 63;
        const int t_lim = min(BC, q_pos_max - p_pos0 + 1);
        const bool is_zone1 = (!is_swa) && (p_pos1 <= (q_pos_min - INK2_NEAR_WINDOW));

        for (int t0 = 0; t0 < t_lim; t0 += 4) {          // 4-key micro tiles
            float sc[QPW][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = t0 + u, k_pos = p_pos0 + t;
                if (!is_zone1 && t >= t_lim) {
#pragma unroll
                    for (int r = 0; r < QPW; ++r) sc[r][u] = -INFINITY;
                    continue;
                }
                const int32_t k_i32 = s_k_qs[t][lane];
                const float kd = s_k_d[t][blk];
                const float k0 = (float)(int8_t)(k_i32 & 0xff), k1 = (float)(int8_t)((k_i32 >> 8) & 0xff),
                            k2 = (float)(int8_t)((k_i32 >> 16) & 0xff), k3 = (float)(int8_t)((k_i32 >> 24) & 0xff);
#pragma unroll
                for (int r = 0; r < QPW; ++r) {
                    float s = qf[r][0] * k0 + qf[r][1] * k1 + qf[r][2] * k2 + qf[r][3] * k3;
                    s *= kd;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (!is_zone1) {
                        const int dist = q_pos[r] - k_pos;
                        if (!q_valid[r] || dist < 0 || (is_swa && dist >= INK2_NEAR_WINDOW)) s = -INFINITY;
                        else if (dist < INK2_NEAR_WINDOW) {
                            const int ql = q_wave0 + r;
                            s += BIAS_F32 ? ((const float*)profiles)[((size_t)ql * 24 + q_h) * 1024 + dist]
                                          : __half2float(__ushort_as_half(profiles[((size_t)ql * 24 + q_h) * 1024 + dist]));
                        }
                    }
                    sc[r][u] = s;
                }
            }
#pragma unroll
            for (int r = 0; r < QPW; ++r) {              // online softmax (no sink in tiles)
                const float m_blk = fmaxf(fmaxf(sc[r][0], sc[r][1]), fmaxf(sc[r][2], sc[r][3]));
                if (m_blk > -INFINITY) {
                    const float m_new = fmaxf(m[r], m_blk);
                    const float alpha = (m[r] > -INFINITY) ? expf(m[r] - m_new) : 0.0f;
                    l[r] *= alpha; acc[r][0] *= alpha; acc[r][1] *= alpha; acc[r][2] *= alpha; acc[r][3] *= alpha;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float p_u = (sc[r][u] > -INFINITY) ? expf(sc[r][u] - m_new) : 0.0f;
                        sc[r][u] = p_u; l[r] += p_u;
                    }
                    m[r] = m_new;
                } else { sc[r][0] = sc[r][1] = sc[r][2] = sc[r][3] = 0.0f; }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {                // P*V: v read once, used by 4 queries
                const int t = t0 + u;
                if (!is_zone1 && t >= t_lim) break;
                const int32_t v_i32 = s_v_qs[t][lane];
                const float vd = s_v_d[t][blk];
                const float v0 = vd * (float)(int8_t)(v_i32 & 0xff);
                const float v1 = vd * (float)(int8_t)((v_i32 >> 8) & 0xff);
                const float v2 = vd * (float)(int8_t)((v_i32 >> 16) & 0xff);
                const float v3 = vd * (float)(int8_t)((v_i32 >> 24) & 0xff);
#pragma unroll
                for (int r = 0; r < QPW; ++r) {
                    acc[r][0] = fmaf(sc[r][u], v0, acc[r][0]); acc[r][1] = fmaf(sc[r][u], v1, acc[r][1]);
                    acc[r][2] = fmaf(sc[r][u], v2, acc[r][2]); acc[r][3] = fmaf(sc[r][u], v3, acc[r][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < QPW; ++r) {                      // sink once + output gate fused
        if (!q_valid[r]) continue;
        const int ql = q_wave0 + r;
        const float lse = m[r] + logf(l[r]);
        const float sink_scale = 1.0f / (1.0f + expf(sink_in[(size_t)ql * 24 + q_h] - lse));
        const float inv_l_sink = sink_scale / l[r];
        const size_t base_out = ((size_t)ql * 24 + q_h) * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = 1.0f / (1.0f + expf(-__half2float(__ushort_as_half(gate_in[base_out + i]))));
            attn_out[base_out + i] = __half_as_ushort(__float2half(acc[r][i] * inv_l_sink * g));
        }
    }
}

// ---- the chunk prompt's flash form (ported verbatim from the reference inkling_attend.cu,
//      the DPP8 lane-prob variant, with the three adapter points) ----
// attend_flash(): a block takes kTokens tokens of one K/V group. Eight threads own a token: its 3 query heads (which
// share the keys, the mask and the distances) over an eighth of the head's values each, float4 w = lane + 8 i, so
// that 8 threads read 128 consecutive bytes of a key. Keys come kKeys at a time, loaded a block ahead into registers
// and dequantized once into shared memory as the plain kernels dequantize them, with the slice of the relative table
// their distances need; the 8 parts of a score meet by DPP8 moves. A block of keys starts at a multiple of kKeys, so
// a token's keys fall into the same blocks whatever tokens share its launch; a block it attends none of leaves its
// sums as they were. On RX 6700 XT, 16 tokens and 16 keys beat 32 and 8 tokens and 32 keys (which spilled).
constexpr int kTokens = 16, kKeys = 16, kSplit = 8, kFlashThreads = kSplit * kTokens;
constexpr int kVec = INK2_HEAD_DIM / 4 / kSplit;          // float4s of a head a thread owns
constexpr int kRelative = 16, kExtent = INK2_NEAR_WINDOW, kGroup = INK2_Q_HEADS / INK2_KV_HEADS;
constexpr int kRelPart = kRelative / kSplit;              // relative terms a thread owns
constexpr int kSlice = kTokens + kKeys - 1;
constexpr float kLog2e = 1.4426950408889634f;   // the softmax runs in powers of 2: scores and the sink times log2(e)
// the sink in those units, finite: a running maximum of +-inf would make exp2f(inf - inf)
__device__ float sink2(float x) { return fminf(fmaxf(x * kLog2e, -FLT_MAX), FLT_MAX); }

// A thread's share of a block of keys as the cache holds it, loaded a block ahead (flash_kernel): kLoads float4s of
// K and of V, as codes and their scales (Q8_0).
constexpr int kLoads = kKeys * (INK2_HEAD_DIM / 4) / kFlashThreads;
struct RawFlash {
    char4 k[kLoads], v[kLoads];
    __half ks[kLoads], vs[kLoads];
};

// ADAPTER 1: this tree's paged Q8 KV (KvPageQ8SoA, page-table indirection, SoA within the page)
// instead of the reference's ring-indexed AoS view.
__device__ void fetch_flash(RawFlash& raw, const KvPageQ8SoA* const* pages, int is_swa, int64_t kb, int64_t kmin,
                            int64_t kmax, int g, int tid) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int at_i = tid + i * kFlashThreads, c = at_i / (INK2_HEAD_DIM / 4), w = at_i % (INK2_HEAD_DIM / 4);
        const int64_t key = kb + c;
        const bool in = key >= kmin && key <= kmax;   // no stale or unwritten rows: their weight is 0
        if (in) {
            const int pageno = is_swa ? ((int)(key >> 6) & (INK2_SWA_PAGES - 1)) : (int)(key >> 6);
            const KvPageQ8SoA* page = pages[pageno];
            const int idx = (int)(key & (INK2_PAGE_TOKENS - 1));
            raw.k[i] = *reinterpret_cast<const char4*>(&page->k_qs[g][idx][w]);
            raw.v[i] = *reinterpret_cast<const char4*>(&page->v_qs[g][idx][w]);
            raw.ks[i] = __ushort_as_half(page->k_d[g][idx][w >> 3]);
            raw.vs[i] = __ushort_as_half(page->v_d[g][idx][w >> 3]);
        } else {
            raw.k[i] = make_char4(0, 0, 0, 0);
            raw.v[i] = make_char4(0, 0, 0, 0);
            raw.ks[i] = __float2half(0.f);
            raw.vs[i] = __float2half(0.f);
        }
    }
}

__device__ float4 unpack_flash(const RawFlash& raw, int i, bool value) {
    const char4 x = value ? raw.v[i] : raw.k[i];
    const float s = __half2float(value ? raw.vs[i] : raw.ks[i]);
    return make_float4((float) x.x * s, (float) x.y * s, (float) x.z * s, (float) x.w * s);
}

// lane ^ X within each group of 8 lanes, as one VALU move (DPP8, gfx10 and later) rather than through LDS
template <int X> __device__ float xor8(float v) {
    constexpr int sel = (0 ^ X) | (1 ^ X) << 3 | (2 ^ X) << 6 | (3 ^ X) << 9 | (4 ^ X) << 12 | (5 ^ X) << 15 |
                        (6 ^ X) << 18 | (7 ^ X) << 21;
    return __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(v), sel));
}

// Broadcast a key's FP32 probability from its owning lane within each group of 8.
template <int Owner> __device__ float owner8(float v) {
    constexpr int sel = Owner | Owner << 3 | Owner << 6 | Owner << 9 | Owner << 12 | Owner << 15 |
                        Owner << 18 | Owner << 21;
    return __int_as_float(__builtin_amdgcn_mov_dpp8(__float_as_int(v), sel));
}

// The fully unrolled caller makes owner constant and removes this switch before ISA generation.
__device__ __forceinline__ float broadcast8(float v, int owner) {
    switch (owner) {
        case 0: return owner8<0>(v);
        case 1: return owner8<1>(v);
        case 2: return owner8<2>(v);
        case 3: return owner8<3>(v);
        case 4: return owner8<4>(v);
        case 5: return owner8<5>(v);
        case 6: return owner8<6>(v);
        default: return owner8<7>(v);
    }
}

__device__ int64_t flash_oldest(int64_t end, int window) { return window > 0 && end > window ? end - window : 0; }

template <bool LaneProb = false>
__global__ void __launch_bounds__(kFlashThreads)
flash_kernel(const float* __restrict__ q, const float* __restrict__ rel, const uint16_t* __restrict__ table,
             const float* __restrict__ sink, const float* __restrict__ gate,
             const KvPageQ8SoA* const* __restrict__ pages, uint16_t* __restrict__ out,
             int64_t pos, int n, int window, int is_swa) {
    __shared__ float4 ks[kKeys][INK2_HEAD_DIM / 4];
    __shared__ float4 vs[kKeys][INK2_HEAD_DIM / 4];
    __shared__ float ts[kSlice * kRelative];
    const int tid = threadIdx.x, part = tid % kSplit, tl = tid / kSplit, g = blockIdx.y;
    const int t0 = blockIdx.x * kTokens, last = min(t0 + kTokens, n) - 1, t = min(t0 + tl, last);
    const bool live = t0 + tl < n;
    const int64_t p = pos + t, lo = flash_oldest(p + 1, window);
    const int64_t kmin = flash_oldest(pos + t0 + 1, window), kmax = pos + last;
    const size_t qh0 = (size_t) t * INK2_Q_HEADS + g * kGroup;   // the token's first head of the group

    float qr[kGroup][4 * kVec], o[kGroup][4 * kVec], rr[kGroup][kRelPart], m[kGroup], l[kGroup], lc[kGroup];
#pragma unroll
    for (int r = 0; r < kGroup; ++r) {
        const float4* qv = reinterpret_cast<const float4*>(q + (qh0 + r) * INK2_HEAD_DIM);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            const float4 x = qv[part + kSplit * i];
            qr[r][4 * i] = x.x, qr[r][4 * i + 1] = x.y, qr[r][4 * i + 2] = x.z, qr[r][4 * i + 3] = x.w;
            o[r][4 * i] = o[r][4 * i + 1] = o[r][4 * i + 2] = o[r][4 * i + 3] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < kRelPart; ++i) rr[r][i] = rel[(qh0 + r) * kRelative + part * kRelPart + i] * kLog2e;
        // the sink's term, exp(sink - m), joins l at the end; m stays finite, so masked keys give exp(-inf) = 0
        m[r] = sink2(sink[qh0 + r]);
        l[r] = lc[r] = 0.f;
    }

    RawFlash raw;
    fetch_flash(raw, pages, is_swa, kmin / kKeys * kKeys, kmin, kmax, g, tid);
    for (int64_t kb = kmin / kKeys * kKeys; kb <= kmax; kb += kKeys) {
        __syncthreads();   // the block before has been read
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int at_i = tid + i * kFlashThreads, c = at_i / (INK2_HEAD_DIM / 4), w = at_i % (INK2_HEAD_DIM / 4);
            ks[c][w] = unpack_flash(raw, i, false);
            vs[c][w] = unpack_flash(raw, i, true);
        }
        if (kb + kKeys <= kmax) fetch_flash(raw, pages, is_swa, kb + kKeys, kmin, kmax, g, tid);   // under this block's work
        // ts[j]: the table row of distance pos + t0 - (kb + kKeys - 1) + j, zero past the bias's extent
        // ADAPTER 3: this tree's table is fp16 [term][distance] (the reference's was fp32 [distance][term])
        const int64_t dlo = pos + t0 - (kb + kKeys - 1);
        for (int i = tid; i < kSlice * kRelative; i += kFlashThreads) {
            const int64_t d = dlo + i / kRelative;
            ts[i] = d >= 0 && d < kExtent ? __half2float(__ushort_as_half(table[(i % kRelative) * kExtent + d])) : 0.f;
        }
        __syncthreads();

        float s[kGroup][LaneProb ? kKeys / kSplit : kKeys];
        if constexpr (LaneProb) {
#pragma unroll
            for (int r = 0; r < kGroup; ++r) s[r][0] = s[r][1] = 0.f;
        }
#pragma unroll
        for (int c = 0; c < kKeys; ++c) {
            float dot[kGroup] = {};
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                const float4 x = ks[c][part + kSplit * i];
#pragma unroll
                for (int r = 0; r < kGroup; ++r) {
                    dot[r] = fmaf(qr[r][4 * i], x.x, dot[r]);
                    dot[r] = fmaf(qr[r][4 * i + 1], x.y, dot[r]);
                    dot[r] = fmaf(qr[r][4 * i + 2], x.z, dot[r]);
                    dot[r] = fmaf(qr[r][4 * i + 3], x.w, dot[r]);
                }
            }
            const float* tr = ts + (tl + kKeys - 1 - c) * kRelative + part * kRelPart;
#pragma unroll
            for (int r = 0; r < kGroup; ++r) {
                // ADAPTER 2: this tree's queries are pre-scaled by tau / sqrt(128) - kLog2e only here
                float score = dot[r] * kLog2e;
#pragma unroll
                for (int i = 0; i < kRelPart; ++i) score = fmaf(rr[r][i], tr[i], score);
                if constexpr (LaneProb) {
                    score += xor8<1>(score);
                    score += xor8<2>(score);
                    score += xor8<4>(score);
                    const int64_t key = kb + c;
                    // This is a cndmask, not divergent execution around the DPP8 reductions.
                    if (part == c % kSplit) s[r][c / kSplit] = key < lo || key > p ? -INFINITY : score;
                } else {
                    s[r][c] = score;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kGroup; ++r) {
            if constexpr (LaneProb) {
                float top = fmaxf(s[r][0], s[r][1]);
                top = fmaxf(top, xor8<1>(top));
                top = fmaxf(top, xor8<2>(top));
                top = fmaxf(top, xor8<4>(top));
                // Every lane gets the same maximum.
                const float mn = fmaxf(m[r], top), shrink = exp2f(m[r] - mn);
                m[r] = mn;
                l[r] *= shrink;
                lc[r] *= shrink;
#pragma unroll
                for (int i = 0; i < 4 * kVec; ++i) o[r][i] *= shrink;
                s[r][0] = exp2f(s[r][0] - mn);
                s[r][1] = exp2f(s[r][1] - mn);
            } else {
                float top = -INFINITY;
#pragma unroll
                for (int c = 0; c < kKeys; ++c) {
                    float x = s[r][c];
                    x += xor8<1>(x);
                    x += xor8<2>(x);
                    x += xor8<4>(x);
                    const int64_t key = kb + c;
                    s[r][c] = key < lo || key > p ? -INFINITY : x;
                    top = fmaxf(top, s[r][c]);
                }
                // a block the row attends none of scales by exp(0) and adds exp(-inf): it changes nothing
                const float mn = fmaxf(m[r], top), shrink = exp2f(m[r] - mn);
                m[r] = mn;
                l[r] *= shrink;
                lc[r] *= shrink;
#pragma unroll
                for (int i = 0; i < 4 * kVec; ++i) o[r][i] *= shrink;
                // a block's share can be below the running sum's rounding (one key far above the rest of a long row):
                // the block's own sum first, then a compensated sum over the blocks
                float sum = 0.f;
#pragma unroll
                for (int c = 0; c < kKeys; ++c) {
                    s[r][c] = exp2f(s[r][c] - mn);
                    sum += s[r][c];
                }
                const float y = sum - lc[r], next = l[r] + y;
                lc[r] = (next - l[r]) - y;
                l[r] = next;
            }
        }
        if constexpr (LaneProb) {
            float sum[kGroup] = {};
#pragma unroll
            for (int c = 0; c < kKeys; ++c) {
                float prob[kGroup];
#pragma unroll
                for (int r = 0; r < kGroup; ++r) {
                    prob[r] = broadcast8(s[r][c / kSplit], c % kSplit);
                    // Match the original sequential 16-key denominator sum; no new tree-sum rounding.
                    sum[r] += prob[r];
                }
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    const float4 x = vs[c][part + kSplit * i];
#pragma unroll
                    for (int r = 0; r < kGroup; ++r) {
                        o[r][4 * i] = fmaf(prob[r], x.x, o[r][4 * i]);
                        o[r][4 * i + 1] = fmaf(prob[r], x.y, o[r][4 * i + 1]);
                        o[r][4 * i + 2] = fmaf(prob[r], x.z, o[r][4 * i + 2]);
                        o[r][4 * i + 3] = fmaf(prob[r], x.w, o[r][4 * i + 3]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < kGroup; ++r) {
                // The compensated sum across key blocks is unchanged; l/lc are not used by PV.
                const float y = sum[r] - lc[r], next = l[r] + y;
                lc[r] = (next - l[r]) - y;
                l[r] = next;
            }
        } else {
#pragma unroll
            for (int c = 0; c < kKeys; ++c) {
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    const float4 x = vs[c][part + kSplit * i];
#pragma unroll
                    for (int r = 0; r < kGroup; ++r) {
                        o[r][4 * i] = fmaf(s[r][c], x.x, o[r][4 * i]);
                        o[r][4 * i + 1] = fmaf(s[r][c], x.y, o[r][4 * i + 1]);
                        o[r][4 * i + 2] = fmaf(s[r][c], x.z, o[r][4 * i + 2]);
                        o[r][4 * i + 3] = fmaf(s[r][c], x.w, o[r][4 * i + 3]);
                    }
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < kGroup; ++r) {
        l[r] += exp2f(sink2(sink[qh0 + r]) - m[r]);
        const size_t at = (qh0 + r) * INK2_HEAD_DIM;
#pragma unroll
        for (int i = 0; i < kVec; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t d = at + 4 * (part + kSplit * i) + j;
                // ADAPTER (this tree): the gate arrives as fp32 (the raw y_gate rows) and the output
                // is fp16, not fp32.
                out[d] = __half_as_ushort(__float2half(o[r][4 * i + j] / l[r] / (1.f + expf(-gate[d]))));
            }
    }
}

}  // namespace

void inkling2_attn_decode_gate_f32(const float* q_f32, const uint16_t* rel_table,
                                    const float* s_r, const float* sink_in, const float* gate_in,
                                    const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                    float* parts_m, float* parts_l, float* parts_acc,
                                    int q_pos, int kv_len, bool is_swa, int splits, void* stream) {
    inkling2_attn_decode_gate_f32_pos(q_f32, rel_table, s_r, sink_in, gate_in, kv_page_ptrs, attn_out, parts_m, parts_l,
                                      parts_acc, q_pos, kv_len, is_swa, splits, nullptr, nullptr, stream);
}

void inkling2_attn_decode_gate_f32_pos(const float* q_f32, const uint16_t* rel_table,
                                        const float* s_r, const float* sink_in, const float* gate_in,
                                        const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                        float* parts_m, float* parts_l, float* parts_acc,
                                        int q_pos, int kv_len, bool is_swa, int splits, const int* posp,
                                        float* bias_row, void* stream) {
    dim3 grid((unsigned)INK2_KV_HEADS, (unsigned)splits);
    if (bias_row)   // the visit's bias row first (24 x 1024 values), then the scorer reads it
        inkling2_rel_bias_row_kernel<<<dim3(INK2_Q_HEADS, 4), 256, 0, (cudaStream_t)stream>>>(rel_table, s_r, bias_row);
    inkling2_attn_splitk_gqa<<<grid, 32, 0, (cudaStream_t)stream>>>(
        q_f32, rel_table, s_r, kv_page_ptrs, parts_m, parts_l, parts_acc,
        q_pos, kv_len, splits, is_swa ? 1 : 0, posp, bias_row);
    inkling2_attn_final<true><<<INK2_Q_HEADS, 128, 0, (cudaStream_t)stream>>>(
        parts_m, parts_l, parts_acc, sink_in, gate_in, attn_out, splits);
}

void inkling2_attn_decode(const float* q_f32, const uint16_t* rel_table,
                          const float* s_r, const float* sink_in, const uint16_t* gate_in,
                          const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                          float* parts_m, float* parts_l, float* parts_acc,
                          int q_pos, int kv_len, bool is_swa, int splits, void* stream) {
    dim3 grid((unsigned)INK2_KV_HEADS, (unsigned)splits);
    inkling2_attn_splitk_gqa<<<grid, 32, 0, (cudaStream_t)stream>>>(
        q_f32, rel_table, s_r, kv_page_ptrs, parts_m, parts_l, parts_acc,
        q_pos, kv_len, splits, is_swa ? 1 : 0, nullptr, nullptr);
    inkling2_attn_final<false><<<INK2_Q_HEADS, 128, 0, (cudaStream_t)stream>>>(
        parts_m, parts_l, parts_acc, sink_in, gate_in, attn_out, splits);
}

void inkling2_kv_write(KvPageQ8SoA* const* kv_page_ptrs, const float* k_cur, const float* v_cur,
                       int pos, bool is_swa, void* stream) {
    inkling2_kv_write_kernel<<<INK2_KV_HEADS, 32, 0, (cudaStream_t)stream>>>(
        kv_page_ptrs, k_cur, v_cur, pos, is_swa ? 1 : 0);
}

void inkling2_prefill_attn(const float* q_f32, const uint16_t* profiles,
                           const float* sink_in, const uint16_t* gate_in,
                           const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                           int past_len, int S_q, bool is_swa, void* stream) {
    dim3 grid(INK2_Q_HEADS, (unsigned)((S_q + 31) / 32));
    inkling2_prefill_attn_kernel<false><<<grid, 256, 0, (cudaStream_t)stream>>>(
        q_f32, profiles, sink_in, gate_in, kv_page_ptrs, attn_out,
        past_len, S_q, is_swa ? 1 : 0);
}

// The chunked path: the same attention with the fp32 bias rows (decode class).
void inkling2_prefill_attn_biasf32(const float* q_f32, const float* bias_rows,
                                   const float* sink_in, const uint16_t* gate_in,
                                   const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                   int past_len, int S_q, bool is_swa, void* stream) {
    dim3 grid(INK2_Q_HEADS, (unsigned)((S_q + 31) / 32));
    inkling2_prefill_attn_kernel<true><<<grid, 256, 0, (cudaStream_t)stream>>>(
        q_f32, (const uint16_t*)bias_rows, sink_in, gate_in, kv_page_ptrs, attn_out,
        past_len, S_q, is_swa ? 1 : 0);
}

// The chunked path through the DPP8 flash form: the rel bias folded in-kernel from the fp16
// [16][1024] table, the gate read as fp32, the output written fp16.  LaneProb on (the relay's
// flash_kernel<true, true>); the sink joins once at the end, as in the decode path.
void inkling2_prefill_attn_flash(const float* q_f32, const float* rel_rows, const uint16_t* rel_table,
                                 const float* sink_in, const float* gate_f32,
                                 const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                 int past_len, int S_q, bool is_swa, void* stream) {
    const dim3 grid((unsigned)((S_q + kTokens - 1) / kTokens), INK2_KV_HEADS);
    flash_kernel<true><<<grid, kFlashThreads, 0, (cudaStream_t)stream>>>(
        q_f32, rel_rows, rel_table, sink_in, gate_f32, kv_page_ptrs, attn_out,
        past_len, S_q, is_swa ? INK2_NEAR_WINDOW : 0, is_swa ? 1 : 0);
}

// ---- visit orchestration (M2c) ----
namespace {

__global__ void inkling2_conv4_save_visits(
    float* __restrict__ k_state, float* __restrict__ v_state,   // [48][3][8][128]
    const float* __restrict__ k_cur, const float* __restrict__ v_cur, int slot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;        // 48*8*128 values
    if (i >= 48 * 8 * 128) return;
    const float kc = k_cur[i % (8 * 128)], vc = v_cur[i % (8 * 128)];
    const size_t base = ((size_t)(i / (8 * 128)) * INK2_CONV_STATE + slot) * (8 * 128) + (i % (8 * 128));
    k_state[base] = kc;
    v_state[base] = vc;
}

__global__ void inkling2_conv4_save_kernel(float* __restrict__ k_state, float* __restrict__ v_state,
                                           const float* __restrict__ k_cur, const float* __restrict__ v_cur,
                                           int visit, int n_visits, int slot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // 8*128 values
    if (i >= 8 * 128) return;
    k_state[((size_t)visit * INK2_CONV_STATE + slot) * (8 * 128) + i] = k_cur[i];
    v_state[((size_t)visit * INK2_CONV_STATE + slot) * (8 * 128) + i] = v_cur[i];
}

// profiles[h][:] = R[h][:16] @ rel_table[16][1024]; fp32 accumulate, fp16 store. One thread per output.
__global__ void inkling2_profiles_gemm_visits(
    const float* __restrict__ r,              // [48][24][16]
    const uint16_t* __restrict__ vrel,        // [48][16][1024]
    uint16_t* __restrict__ out,               // [48][24][1024]
    const int rows_per_visit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 48 * rows_per_visit * 1024;
    if (idx >= total) return;
    const int v = idx / (rows_per_visit * 1024);
    const int rest = idx - v * rows_per_visit * 1024;
    const int h = rest >> 10, dist = rest & 1023;
    const uint16_t* rel = vrel + (size_t)v * 16 * 1024;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        acc += r[(size_t)v * rows_per_visit * 16 + h * 16 + i] * __half2float(__ushort_as_half(rel[i * 1024 + dist]));
    out[idx] = __half_as_ushort(__float2half(acc));
}

__global__ void inkling2_profiles_gemm_kernel(const float* __restrict__ r, const uint16_t* __restrict__ rel_table,
                                              uint16_t* __restrict__ out, int rows) {
    __shared__ uint16_t s_rel[16 * 1024];
    for (int i = threadIdx.x; i < 16 * 1024; i += blockDim.x) s_rel[i] = rel_table[i];
    __syncthreads();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * 1024) return;
    const int h = idx >> 10, dist = idx & 1023;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        acc += r[h * 16 + i] * __half2float(__ushort_as_half(s_rel[i * 1024 + dist]));
    out[idx] = __half_as_ushort(__float2half(acc));
}

}  // namespace

// M2e slice 2b: the attention PREP per basalt prepare_kernel/prep.cuh, adapted to the strata
// data structures. One block (128 threads = 4 warps) per (row, kv head): warp 0 keys, warp 1
// values, warp 2 the query heads 3g/3g+1, warp 3 query head 3g+2 plus the relative states and
// sinks. K/V: the 4-tap convolution over the raw projection ring (static per-channel taps from
// attn_{k,v}_conv plus, on full layers, the per-token dynamic taps of attn_{k,v}_conv_proj),
// val = (conv + raw) * inv_k with inv_k = full ? 1/3 : rsqrt(5); keys clipped by
// min(qk_clip/(|val|+1e-6), 1), values RMS-normalized; quantized Q8_0 into the visit's page and
// the raw row saved to the conv ring. Q: y*q_clip per dim, f = min(qk_clip/(|q|+1e-6),1)*tau with
// tau = full ? 1 + log_alpha*log(max((p+1)/log_floor,1)) : 1, quantized Q8_0 per 32-dim block.
// Rel: y*rel_clip rows with the same clip*tau. Sink: the projection as it is.
namespace {

__global__ __launch_bounds__(128) void inkling2_attn_prep_kernel(
    const float* __restrict__ y_q,        // [3072] this visit's q projection row
    const float* __restrict__ y_k,        // [1024]
    const float* __restrict__ y_v,        // [1024]
    const float* __restrict__ y_rel,      // [384]
    const float* __restrict__ y_sink,     // [24]
    const float* __restrict__ taps_k,     // [1024][4] static per-channel taps
    const float* __restrict__ taps_v,     // [1024][4]
    const float* __restrict__ dyn_k,      // [32] per-token taps (full layers) or null
    const float* __restrict__ dyn_v,      // [32] or null
    const float* __restrict__ q_clip,     // [24][128]
    const float* __restrict__ rel_clip,   // [24][16]
    float* __restrict__ conv_ring_k,      // [3][1024] raw rows, slot pos%3
    float* __restrict__ conv_ring_v,
    KvPageQ8SoA* const* __restrict__ page_table, int pos, int is_swa,
    float* __restrict__ out_qf,           // [24][128]: the clipped (tau-scaled) query row, in float
    float* __restrict__ out_sr,           // [24][16]
    float* __restrict__ out_sink,         // [24]
    const float qk_clip, const float rel_clip_v,
    const float log_alpha, const float log_floor,
    const int* __restrict__ posp,
    const int tok, const int row_pos0, const int ring_from,
    const float* __restrict__ tail_k, const float* __restrict__ tail_v) {   // tok < 0: the batched rows launch (blockIdx.x = the token
    if (posp) pos = *posp;                 // row; row_pos0 anchors the in-chunk taps to the y rows)
    const int t = tok < 0 ? (int)blockIdx.x : tok;
    const float* const y_k0 = y_k;
    const float* const y_v0 = y_v;
    if (t > 0) {   // the single-token launchers pass the pointers already offset
        y_q += (size_t)t * 3072;
        y_k += (size_t)t * 1024;
        y_v += (size_t)t * 1024;
        y_rel += (size_t)t * 384;
        y_sink += (size_t)t * 24;
        if (dyn_k) dyn_k += (size_t)t * 32;
        if (dyn_v) dyn_v += (size_t)t * 32;
        pos += t;
        out_qf += (size_t)t * 3072;
        out_sr += (size_t)t * 384;
        out_sink += (size_t)t * 24;
    }
    const int g = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float tau = is_swa ? 1.0f : 1.0f + log_alpha * logf(fmaxf((float)(pos + 1) / log_floor, 1.0f));
    if (w < 2) {
        // keys / values of head g
        const bool key = (w == 0);
        const float* taps = key ? taps_k : taps_v;
        const float* dyn = key ? dyn_k : dyn_v;
        const float* y = key ? y_k : y_v;
        float* ring = key ? conv_ring_k : conv_ring_v;
        const float inv_k = is_swa ? rsqrtf(5.0f) : 1.0f / 3.0f;   // basalt: full ? 1/3 : rsqrt(kConv+1)
        float val[4], raw[4], ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = g * INK2_HEAD_DIM + lane * 4 + u;
            float acc = 0.0f;
            raw[u] = y[c];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ppos = pos - j;
                const float x = (ppos < 0) ? 0.0f
                    : (ppos == pos) ? raw[u]
                    : (ppos >= row_pos0) ? (key ? y_k0 : y_v0)[(size_t)(ppos - row_pos0) * 1024 + c]
                                        : (key ? (tail_k ? tail_k + (size_t)(row_pos0 - 1 - ppos) * 1024
                                     : (const float*)conv_ring_k + (size_t)(ppos % 3) * 1024)
                           : (tail_v ? tail_v + (size_t)(row_pos0 - 1 - ppos) * 1024
                                     : (const float*)conv_ring_v + (size_t)(ppos % 3) * 1024))[c];
                float t = taps[(size_t)c * 4 + (3 - j)];
                if (dyn) t += dyn[g * 4 + j];
                acc = fmaf(t, x, acc);
            }
            // the ring keeps 3 slots, so tap j = 3 (pos - 3) reads slot pos % 3: the store of this
            // token's raw row must follow the taps (before the fix it preceded them and the oldest
            // tap multiplied the current token from position 3 on)
            if (pos >= ring_from) ring[(size_t)(pos % 3) * 1024 + c] = raw[u];
            val[u] = (acc + raw[u]) * inv_k;
            ss = fmaf(val[u], val[u], ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        // the value norm as the reference's rms_norm: an exact 1/sqrt in fp32, not the approximate
        // rsqrtf - the fp16 Q8 scale of a block sits on rounding ties often enough that the one-ulp
        // difference flips codes by one (attn-test, position 3)
        const float f = key ? fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f)
                            : 1.0f / sqrtf(ss / (float)INK2_HEAD_DIM + 1e-6f);
        // Q8_0 per 32-dim block into the page (same semantics as the pinned writer)
        KvPageQ8SoA* page = page_table[is_swa ? ((pos >> 6) & (INK2_SWA_PAGES - 1)) : (pos >> 6)];
        const int t_idx = pos & 63;
        float am4 = fmaxf(fmaxf(fabsf(val[0] * f), fabsf(val[1] * f)),
                          fmaxf(fabsf(val[2] * f), fabsf(val[3] * f)));
        float ab = am4;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ab = fmaxf(ab, __shfl_xor_sync(0xffffffffu, ab, o));
        const float sc_f = ab > 0.0f ? ab / 127.0f : 0.0f;
        const __half sc_h = __float2half(sc_f);
        const float sc = __half2float(sc_h);
        int32_t word = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float x = val[u] * f;
            const int code = sc > 0.0f ? (int)fminf(127.0f, fmaxf(-127.0f, rintf(x / sc))) : 0;
            word |= (int32_t)(uint32_t)(uint8_t)code << (8 * u);
        }
        (key ? page->k_qs[g][t_idx][lane] : page->v_qs[g][t_idx][lane]) = word;
        if ((lane & 7) == 0)
            (key ? page->k_d[g][t_idx][lane >> 3] : page->v_d[g][t_idx][lane >> 3]) = __half_as_ushort(sc_h);
        return;
    }
    // query heads: warp 2 heads 3g, 3g+1; warp 3 head 3g+2 then rel + sink
    const int h0 = g * 3 + (w == 2 ? 0 : 2);
    const int nh = (w == 2) ? 2 : 1;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k >= nh) break;
        const int h = h0 + k;
        float q[4], ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            q[u] = y_q[(size_t)h * INK2_HEAD_DIM + lane * 4 + u] * q_clip[(size_t)h * INK2_HEAD_DIM + lane * 4 + u];
            ss = fmaf(q[u], q[u], ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        // the clipped, tau-scaled query, folded with the attention scale 1/sqrt(128) (the reference:
        // logits = q . k / sqrt(head_dim) + bias - the bias stays unscaled). Until 5b-2 the scale was
        // nowhere: not in the kernel, not in the prefill, not in any gold, so every test agreed with
        // scores 11.3x too large (PolyStrata's per-stage dump showed the attention output 5x too
        // large at position 0 with identical q, k, v, gate, sink and bias).
        const float fq = fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau * 0.08838834764831845f;
        // the query in float (not Q8_0: see ink2_splitk_core), the clipped row as the scorer reads it
#pragma unroll
        for (int u = 0; u < 4; ++u) out_qf[(size_t)h * INK2_HEAD_DIM + lane * 4 + u] = q[u] * fq;
    }
    if (w == 3) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int h = g * 3 + k;
            float rv = (lane < 16) ? y_rel[(size_t)h * 16 + lane] * rel_clip[(size_t)h * 16 + lane] : 0.0f;
            float rs = rv * rv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, o);
            const float fr = fminf(rel_clip_v / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
            if (lane < 16) out_sr[(size_t)h * 16 + lane] = rv * fr;
            if (lane == 0) out_sink[h] = y_sink[h];
        }
    }
}

}  // namespace

void inkling2_attn_prep(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                        const float* y_sink, const float* taps_k, const float* taps_v,
                        const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                        float* conv_ring_k, float* conv_ring_v, KvPageQ8SoA* const* page_table,
                        int pos, bool is_swa, float* out_qf, float* out_sr,
                        float* out_sink, float qk_clip, float rel_clip_v, float log_alpha,
                        float log_floor, void* stream) {
    inkling2_attn_prep_pos(y_q, y_k, y_v, y_rel, y_sink, taps_k, taps_v, dyn_k, dyn_v, q_clip, rel_clip,
                           conv_ring_k, conv_ring_v, page_table, pos, is_swa, out_qf, out_sr, out_sink, qk_clip,
                           rel_clip_v, log_alpha, log_floor, nullptr, stream);
}

void inkling2_attn_prep_pos(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                             const float* y_sink, const float* taps_k, const float* taps_v,
                             const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                             float* conv_ring_k, float* conv_ring_v, KvPageQ8SoA* const* page_table,
                             int pos, bool is_swa, float* out_qf, float* out_sr,
                             float* out_sink, float qk_clip, float rel_clip_v, float log_alpha,
                             float log_floor, const int* posp, void* stream) {
    // row_pos0 = INT_MAX: the sibling-row branch is dead for a single-row launch (the taps read
    // the ring/tail, which is correct at ANY position) - a baked capture-time pos made graph
    // replays read rows of the current token's projection buffer as "siblings" (garbage K/V that
    // compounds until the replay faults; recapture-per-decode was green, this is the fix).
    inkling2_attn_prep_kernel<<<dim3(1, INK2_KV_HEADS), 128, 0, (cudaStream_t)stream>>>(
        y_q, y_k, y_v, y_rel, y_sink, taps_k, taps_v, dyn_k, dyn_v, q_clip, rel_clip,
        conv_ring_k, conv_ring_v, page_table, pos, is_swa ? 1 : 0, out_qf, out_sr,
        out_sink, qk_clip, rel_clip_v, log_alpha, log_floor, posp, 0, pos, INT_MAX, nullptr, nullptr);
}

// A prompt batch's prep: one launch for the chunk's rows.  The conv taps of the chunk's own rows
// read the y_k/y_v bases (the ring keeps only the pre-chunk state; each row still writes its raw
// copy and its page), so the rows run without the per-token ring race.
void inkling2_attn_prep_rows(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                             const float* y_sink, const float* taps_k, const float* taps_v,
                             const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                             float* conv_ring_k, float* conv_ring_v, KvPageQ8SoA* const* page_table,
                             int pos0, int rows, bool is_swa, float* out_qf, float* out_sr,
                             float* out_sink, float qk_clip, float rel_clip_v, float log_alpha,
                             float log_floor, const float* tail_k, const float* tail_v, void* stream) {
    inkling2_attn_prep_kernel<<<dim3((unsigned)rows, INK2_KV_HEADS), 128, 0, (cudaStream_t)stream>>>(
        y_q, y_k, y_v, y_rel, y_sink, taps_k, taps_v, dyn_k, dyn_v, q_clip, rel_clip,
        conv_ring_k, conv_ring_v, page_table, pos0, is_swa ? 1 : 0, out_qf, out_sr,
        out_sink, qk_clip, rel_clip_v, log_alpha, log_floor, nullptr, -1, pos0, pos0 + rows - 3, tail_k, tail_v);
}

// ---- the speculative-verify batch (T <= 8 rows, the decode class, the conv rings untouched) ----
namespace {

// The verify PREP: inkling2_attn_prep_kernel's math with the batch's differences - the position is
// *posp + row (a captured graph replays through the pinned->device scalar), the in-chunk conv taps read
// the sibling rows of the y_k/y_v bases, the raw K/V rows go to the visit's shadow bases (the rings stay
// READ-ONLY: their slots keep the last COMMITTED rows' content, which the pre-batch taps of row 0 read).
__global__ __launch_bounds__(128) void inkling2_attn_prep_verify_kernel(
    const float* __restrict__ y_q,        // [rows][3072]
    const float* __restrict__ y_k,        // [rows][1024]
    const float* __restrict__ y_v,
    const float* __restrict__ y_rel,      // [rows][384]
    const float* __restrict__ y_sink,     // [rows][24]
    const float* __restrict__ taps_k,     // [1024][4]
    const float* __restrict__ taps_v,
    const float* __restrict__ dyn_k,      // [rows][32] or null
    const float* __restrict__ dyn_v,
    const float* __restrict__ q_clip, const float* __restrict__ rel_clip,
    const float* __restrict__ conv_ring_k,   // [3][1024] READ-ONLY (the committed rows' raw K/V)
    const float* __restrict__ conv_ring_v,
    float* __restrict__ shadow_k,         // [rows][1024]: this batch's raw rows (the commit writes them
    float* __restrict__ shadow_v,         //   into the rings for the confirmed rows only)
    KvPageQ8SoA* const* __restrict__ page_table, int pos0, int is_swa,
    float* __restrict__ out_qf,           // [rows][24][128]
    float* __restrict__ out_sr,           // [rows][24][16]
    float* __restrict__ out_sink,         // [rows][24]
    const float qk_clip, const float rel_clip_v,
    const float log_alpha, const float log_floor,
    const int* __restrict__ posp) {
    const int tok = blockIdx.x;
    const int p0 = posp ? *posp : pos0;
    const int pos = p0 + tok;
    const float* const y_k0 = y_k;   // the sibling rows' bases (the in-chunk taps)
    const float* const y_v0 = y_v;
    if (tok > 0) {
        y_q += (size_t)tok * 3072;
        y_k += (size_t)tok * 1024;
        y_v += (size_t)tok * 1024;
        y_rel += (size_t)tok * 384;
        y_sink += (size_t)tok * 24;
        if (dyn_k) dyn_k += (size_t)tok * 32;
        if (dyn_v) dyn_v += (size_t)tok * 32;
        out_qf += (size_t)tok * 3072;
        out_sr += (size_t)tok * 384;
        out_sink += (size_t)tok * 24;
    }
    const int g = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float tau = is_swa ? 1.0f : 1.0f + log_alpha * logf(fmaxf((float)(pos + 1) / log_floor, 1.0f));
    if (w < 2) {
        const bool key = (w == 0);
        const float* taps = key ? taps_k : taps_v;
        const float* dyn = key ? dyn_k : dyn_v;
        const float* y = key ? y_k : y_v;
        const float* ring = key ? conv_ring_k : conv_ring_v;
        float* shadow = key ? shadow_k : shadow_v;
        const float* sib = key ? y_k0 : y_v0;
        const float inv_k = is_swa ? rsqrtf(5.0f) : 1.0f / 3.0f;
        float val[4], raw[4], ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = g * INK2_HEAD_DIM + lane * 4 + u;
            float acc = 0.0f;
            raw[u] = y[c];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ppos = pos - j;
                const float x = (ppos < 0) ? 0.0f
                    : (ppos >= p0) ? sib[(size_t)(ppos - p0) * 1024 + c]
                    : ring[(size_t)(ppos % 3) * 1024 + c];
                float t = taps[(size_t)c * 4 + (3 - j)];
                if (dyn) t += dyn[g * 4 + j];
                acc = fmaf(t, x, acc);
            }
            shadow[(size_t)tok * 1024 + c] = raw[u];
            val[u] = (acc + raw[u]) * inv_k;
            ss = fmaf(val[u], val[u], ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float f = key ? fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f)
                            : 1.0f / sqrtf(ss / (float)INK2_HEAD_DIM + 1e-6f);
        KvPageQ8SoA* page = page_table[is_swa ? ((pos >> 6) & (INK2_SWA_PAGES - 1)) : (pos >> 6)];
        const int t_idx = pos & 63;
        float am4 = fmaxf(fmaxf(fabsf(val[0] * f), fabsf(val[1] * f)),
                          fmaxf(fabsf(val[2] * f), fabsf(val[3] * f)));
        float ab = am4;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ab = fmaxf(ab, __shfl_xor_sync(0xffffffffu, ab, o));
        const float sc_f = ab > 0.0f ? ab / 127.0f : 0.0f;
        const __half sc_h = __float2half(sc_f);
        const float sc = __half2float(sc_h);
        int32_t word = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float x = val[u] * f;
            const int code = sc > 0.0f ? (int)fminf(127.0f, fmaxf(-127.0f, rintf(x / sc))) : 0;
            word |= (int32_t)(uint32_t)(uint8_t)code << (8 * u);
        }
        (key ? page->k_qs[g][t_idx][lane] : page->v_qs[g][t_idx][lane]) = word;
        if ((lane & 7) == 0)
            (key ? page->k_d[g][t_idx][lane >> 3] : page->v_d[g][t_idx][lane >> 3]) = __half_as_ushort(sc_h);
        return;
    }
    const int h0 = g * 3 + (w == 2 ? 0 : 2);
    const int nh = (w == 2) ? 2 : 1;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k >= nh) break;
        const int h = h0 + k;
        float q[4], ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            q[u] = y_q[(size_t)h * INK2_HEAD_DIM + lane * 4 + u] * q_clip[(size_t)h * INK2_HEAD_DIM + lane * 4 + u];
            ss = fmaf(q[u], q[u], ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float fq = fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau * 0.08838834764831845f;
#pragma unroll
        for (int u = 0; u < 4; ++u) out_qf[(size_t)h * INK2_HEAD_DIM + lane * 4 + u] = q[u] * fq;
    }
    if (w == 3) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int h = g * 3 + k;
            float rv = (lane < 16) ? y_rel[(size_t)h * 16 + lane] * rel_clip[(size_t)h * 16 + lane] : 0.0f;
            float rs = rv * rv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, o);
            const float fr = fminf(rel_clip_v / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
            if (lane < 16) out_sr[(size_t)h * 16 + lane] = rv * fr;
            if (lane == 0) out_sink[h] = y_sink[h];
        }
    }
}

// The verify final reduce: inkling2_attn_final's merge (the token-sliced parts) with the fused Q8_1
// epilogue - the fp16 rounding first (the value the decode path's separate widen+quantize sees), then
// native_quantize_q8_1_kernel's block math, one warp = one 32-dim block, straight into the o-projection's
// activation (no widen launch).
__global__ void __launch_bounds__(128) inkling2_attn_final_q8_rows(
    const float* __restrict__ parts_m, const float* __restrict__ parts_l,
    const float* __restrict__ parts_acc, const float* __restrict__ sink_in,   // [rows][24]
    const float* __restrict__ gate_in,                                        // [rows][24][128] f32
    uint8_t* __restrict__ q8_out,                                             // [rows][96] Q8_1 blocks
    const int splits) {
    struct Q81B { half2 ds; int8_t qs[32]; };
    const int t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x;
    const size_t tb = (size_t)t * 24 * splits;
    const float* pm = parts_m + tb + (size_t)h * splits;
    const float* pl = parts_l + tb + (size_t)h * splits;
    const float* pa = parts_acc + (tb + (size_t)h * splits) * 128 + lane;
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, pm[s]);
    float l = 0.0f, a = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ms = pm[s];
        const float w = (ms > -INFINITY) ? expf(ms - m) : 0.0f;
        l += pl[s] * w;
        a += pa[(size_t)s * 128] * w;
    }
    const float lse = (l > 0.0f) ? m + logf(l) : -INFINITY;
    const float sink_scale = 1.0f / (1.0f + expf(sink_in[(size_t)t * 24 + h] - lse));
    const float inv_l_sink = (l > 0.0f) ? sink_scale / l : 0.0f;
    const float g = 1.0f / (1.0f + expf(-__half2float(__float2half_rn(gate_in[(size_t)t * 3072 + h * 128 + lane]))));
    const float xi = __half2float(__float2half(a * inv_l_sink * g));
    float am = fabsf(xi), sm = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        sm += __shfl_xor_sync(0xffffffffu, sm, o);
    }
    const float d = q8_1_finite(am / 127.0f);
    Q81B* b = (Q81B*)(q8_out + ((size_t)t * 96 + (size_t)h * 4 + (threadIdx.x >> 5)) * sizeof(Q81B));
    b->qs[threadIdx.x & 31] = q8_1_quant(xi, d, am);
    if ((threadIdx.x & 31) == 0) b->ds = q8_1_ds(d, sm);
}

}  // namespace

// The verify visit's attention: the T rows' bias rows, the split-K scorer (blockIdx.z = row) and the
// fused-Q8 final reduce. parts_* are the caller's token-sliced scratch ([rows][24][splits](x128)).
void inkling2_attn_verify_rows(const float* q_f32, const uint16_t* rel_table, const float* s_r,
                               const float* sink_in, const float* gate_in,
                               const KvPageQ8SoA* const* kv_page_ptrs, uint8_t* q8_out,
                               float* bias_rows, float* parts_m, float* parts_l, float* parts_acc,
                               int q_pos, bool is_swa, int splits, int rows, const int* posp, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;
    inkling2_bias_rows(s_r, rel_table, bias_rows, rows, stream);
    const dim3 grid((unsigned)INK2_KV_HEADS, (unsigned)splits, (unsigned)rows);
    // kv_len serves the eager path only (a captured graph derives it from *posp + gridDim.z)
    inkling2_attn_splitk_gqa<<<grid, 32, 0, s>>>(q_f32, rel_table, s_r, kv_page_ptrs, parts_m, parts_l,
                                                 parts_acc, q_pos, q_pos + rows, splits, is_swa ? 1 : 0, posp, bias_rows);
    const dim3 fgrid((unsigned)INK2_Q_HEADS, (unsigned)rows);
    inkling2_attn_final_q8_rows<<<fgrid, 128, 0, s>>>(parts_m, parts_l, parts_acc, sink_in, gate_in,
                                                      q8_out, splits);
}

// The verify PREP launcher: one launch for the batch's rows (grid (rows, kv heads)).
void inkling2_attn_prep_verify(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                               const float* y_sink, const float* taps_k, const float* taps_v,
                               const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                               const float* conv_ring_k, const float* conv_ring_v,
                               float* shadow_k, float* shadow_v, KvPageQ8SoA* const* page_table,
                               int pos0, bool is_swa, float* out_qf, float* out_sr, float* out_sink,
                               float qk_clip, float rel_clip_v, float log_alpha, float log_floor,
                               int rows, const int* posp, void* stream) {
    inkling2_attn_prep_verify_kernel<<<dim3((unsigned)rows, INK2_KV_HEADS), 128, 0, (cudaStream_t)stream>>>(
        y_q, y_k, y_v, y_rel, y_sink, taps_k, taps_v, dyn_k, dyn_v, q_clip, rel_clip,
        conv_ring_k, conv_ring_v, shadow_k, shadow_v, page_table, pos0, is_swa ? 1 : 0,
        out_qf, out_sr, out_sink, qk_clip, rel_clip_v, log_alpha, log_floor, posp);
}

// Lean 48-visit decode: PREP already wrote pages/rings and produced this token's q8/s_r/sink;
// this runs only the batched scorer + final reduce over all visits.
void inkling2_decode_visit_step_lean(const Inkling2VisitInputs& in, uint16_t* attn_out,
                                     float* parts_scratch, int q_pos, int splits, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 grid(INK2_Q_HEADS, (unsigned)splits, INK2_VISITS);
    inkling2_attn_splitk_visits<<<grid, 32, 0, s>>>(
        in.q_f32, in.rel_table, in.s_r, in.page_ptr_tables,
        parts_scratch, parts_scratch + (size_t)48 * 24 * splits,
        parts_scratch + (size_t)48 * 24 * splits * 2, q_pos, q_pos + 1, splits);
    inkling2_attn_final_visits<<<48 * 24, 32, 0, s>>>(
        parts_scratch, parts_scratch + (size_t)48 * 24 * splits,
        parts_scratch + (size_t)48 * 24 * splits * 2, in.sink, in.gate, attn_out, splits);
}

void inkling2_conv4_save(float* k_state, float* v_state, const float* k_cur, const float* v_cur,
                         int visit, int n_visits, int slot, void* stream) {
    (void)n_visits;
    inkling2_conv4_save_kernel<<<(8 * 128 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        k_state, v_state, k_cur, v_cur, visit, n_visits, slot);
}

void inkling2_profiles_gemm(const float* r, const uint16_t* rel_table, uint16_t* out, int rows, void* stream) {
    const int total = rows * 1024;
    inkling2_profiles_gemm_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        r, rel_table, out, rows);
}

// The chunked prompt path: `rows` row-blocks of 24 (r as [rows][24][16], out as [rows][24][1024]).
__global__ void inkling2_profiles_gemm_rows_kernel(
    const float* __restrict__ r, const uint16_t* __restrict__ rel_table, uint16_t* __restrict__ out, const int rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * 24 * 1024;
    if (idx >= total) return;
    const int tb = idx / (24 * 1024), rest = idx - tb * 24 * 1024;
    const int h = rest >> 10, dist = rest & 1023;
    const float* rr = r + (size_t)tb * 24 * 16 + (size_t)h * 16;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        acc += rr[i] * __half2float(__ushort_as_half(rel_table[(size_t)i * 1024 + dist]));
    out[(size_t)idx] = __half_as_ushort(__float2half(acc));
}

void inkling2_profiles_gemm_rows(const float* r, const uint16_t* rel_table, uint16_t* out, int rows, void* stream) {
    const long long total = (long long)rows * 24 * 1024;
    inkling2_profiles_gemm_rows_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        r, rel_table, out, rows);
}

// The chunked path, decode class: the bias rows in fp32 (the fp16 profiles cache rounds every score's
// bias once and drifted the chunked chain to KL 0.015 against the reference, against <= 0.008 here).
__global__ void inkling2_bias_rows_kernel(
    const float* __restrict__ r,              // [rows][24][16] fp32 (the PREP rows)
    const uint16_t* __restrict__ rel_table,   // [16][1024] fp16
    float* __restrict__ out,                  // [rows][24][1024] fp32
    const int rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * 24 * 1024;
    if (idx >= total) return;
    const int tb = idx / (24 * 1024), rest = idx - tb * 24 * 1024;
    const int h = rest >> 10, dist = rest & 1023;
    const float* rr = r + (size_t)tb * 24 * 16 + (size_t)h * 16;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        acc += rr[i] * __half2float(__ushort_as_half(rel_table[(size_t)i * 1024 + dist]));
    out[(size_t)idx] = acc;
}

void inkling2_bias_rows(const float* r, const uint16_t* rel_table, float* out, int rows, void* stream) {
    const long long total = (long long)rows * 24 * 1024;
    inkling2_bias_rows_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(r, rel_table, out, rows);
}

void inkling2_decode_visit_step_batched(const Inkling2VisitInputs& in, uint16_t* attn_out,
                                        float* parts_scratch, uint16_t* profiles_scratch,
                                        const float* k_cur, const float* v_cur,
                                        int q_pos, int splits, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;
    const int slot = q_pos % INK2_CONV_STATE;
    if (in.conv4_k)
        inkling2_conv4_save_visits<<<(48 * 8 * 128 + 255) / 256, 256, 0, s>>>(
            in.conv4_k, in.conv4_v, k_cur, v_cur, slot);
    dim3 wgrid(48, INK2_KV_HEADS);
    inkling2_kv_write_visits<<<wgrid, 32, 0, s>>>(in.page_ptr_tables, k_cur, v_cur, q_pos);
    inkling2_profiles_gemm_visits<<<(48 * 24 * 1024 + 255) / 256, 256, 0, s>>>(
        in.s_r, in.rel_table, profiles_scratch, 24);
    dim3 grid(INK2_Q_HEADS, (unsigned)splits, INK2_VISITS);
    inkling2_attn_splitk_visits<<<grid, 32, 0, s>>>(
        in.q_f32, in.rel_table, in.s_r, in.page_ptr_tables,
        parts_scratch, parts_scratch + (size_t)48 * 24 * splits,
        parts_scratch + (size_t)48 * 24 * splits * 2,
        q_pos, q_pos + 1, splits);
    inkling2_attn_final_visits<<<48 * 24, 32, 0, s>>>(
        parts_scratch, parts_scratch + (size_t)48 * 24 * splits,
        parts_scratch + (size_t)48 * 24 * splits * 2,
        in.sink, in.gate, attn_out, splits);
}

void inkling2_decode_visit_step(const Inkling2VisitInputs& in, uint16_t* attn_out,
                                float* parts_scratch, uint16_t* profiles_scratch,
                                const float* k_cur, const float* v_cur,
                                int q_pos, int splits, void* stream) {
    const int slot = q_pos % INK2_CONV_STATE;
    for (int v = 0; v < INK2_VISITS; ++v) {
        const bool full = inkling2_visit_is_full(v);
        if (in.conv4_k)
            inkling2_conv4_save(in.conv4_k, in.conv4_v, k_cur, v_cur, v, INK2_VISITS, slot, stream);
        // write the current token into this visit's pages (unit path quantizes; production pre-quantized)
        inkling2_kv_write(const_cast<KvPageQ8SoA* const*>(in.page_ptr_tables[v]), k_cur, v_cur, q_pos,
                          !full, stream);
        // per-visit profiles into the reused scratchpad (the decode scorer folds rel_table*s_r itself;
        // the scratchpad form is what the prefill/M-verify path consumes - computed here so the unit
        // covers the GEMM in the loop too)
        inkling2_profiles_gemm(in.s_r + (size_t)v * 24 * 16, in.rel_table + (size_t)v * 16 * 1024,
                               profiles_scratch, 24, stream);
        inkling2_attn_decode(in.q_f32 + (size_t)v * 24 * 128,
                             in.rel_table + (size_t)v * 16 * 1024,
                             in.s_r + (size_t)v * 24 * 16, in.sink + (size_t)v * 24,
                             in.gate + (size_t)v * 24 * 128, in.page_ptr_tables[v],
                             attn_out + (size_t)v * 24 * 128,
                             parts_scratch, parts_scratch + 24 * splits,
                             parts_scratch + 24 * splits * 2, q_pos, q_pos + 1, !full, splits, stream);
    }
}

}  // namespace strata::kernels
