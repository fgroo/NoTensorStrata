// src/inkling2mini/dspark_kernels.cu - M3c-4: the DSpark kernels' home.
//
// This session's block: the CPU references of the commit stage (mix, block inputs) - the exact
// semantics of Basalt's mix_stage / block_inputs_stage, the parity gold for the GPU ports. The
// device kernels follow in the GPU phase (verification rides bitlab's M2 prefill path at
// S_q = 4..7; the hook anchors to his ForwardHooks). The GPU launchers are stubbed until then:
// they fail with a clear error instead of doing silent CPU fallbacks.

#include "strata/inkling2/dspark_kernels.hpp"
#include "strata/inkling2/dspark.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace strata::inkling2 {

namespace {
__device__ __host__ float bf16_to_f32(uint16_t h) {
    uint32_t f = (uint32_t) h << 16;
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}
} // namespace

void dspark_mix_host(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a,
                     float* out, int64_t out_stride, const int32_t* pos, float* fr, int fr_cap,
                     int32_t* pos3) {
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < kDsMixes; ++j) {
            float ss = 0.f;
            float m[kDsWidth];
            for (int c = 0; c < kDsWidth; ++c) {
                float v = 0.f;
                for (int k = 0; k < kDsTargets; ++k)
                    v += a.alpha[j * kDsTargets + k] * tap[(int64_t) k * tap_stride + (int64_t) r * kDsWidth + c];
                m[c] = v;
                ss += v * v;
            }
            const float inv = 1.f / std::sqrt(ss / (float) kDsWidth + a.eps);
            float* dst = j < kDsMixes - 1
                             ? out + j * out_stride + (int64_t) r * kDsWidth
                             : fr + (int64_t) (pos[r] % fr_cap) * kDsWidth;
            for (int c = 0; c < kDsWidth; ++c) dst[c] = m[c] * inv * a.norm[j][c];
        }
        // pos3 once per row, from mix 0 (the kernel's threadIdx.x < 3 guard)
        for (int k = 0; k < 3; ++k) pos3[(int64_t) r * 3 + k] = pos[r];
    }
}

void dspark_block_inputs_host(const uint16_t* embedding, int32_t anchor, int64_t pos0, int block,
                              const float* embed_norm, float eps, const float* mask, float* x,
                              int32_t* pos3, int32_t* prev, float* state, const float* fr,
                              int fr_cap, float* fr_out, const uint16_t* w1, uint16_t* w1_row) {
    for (int t = 0; t < block; ++t) {
        float* row = x + (int64_t) t * kDsWidth;
        for (int k = 0; k < 3; ++k) pos3[(int64_t) t * 3 + k] = (int32_t) (pos0 + t);
        if (t == 1) {  // the Markov head's start
            *prev = anchor;
            for (int i = 0; i < kDsRank; ++i) state[i] = 0.f;
            std::memcpy(w1_row, w1 + (int64_t) anchor * kDsRank, (size_t) kDsRank * 2);
        }
        if (t == 2) {  // the block copies the Markov context of position pos0 - 1 out of the ring
            const float* src = fr + (int64_t) ((pos0 - 1) % fr_cap) * kDsWidth;
            std::memcpy(fr_out, src, (size_t) kDsWidth * 4);
        }
        if (t > 0) {  // rows 1..7: the mask row
            std::memcpy(row, mask, (size_t) kDsWidth * 4);
            continue;
        }
        // row 0: the anchor's normed embedding
        const uint16_t* e = embedding + (int64_t) anchor * kDsWidth;
        float ss = 0.f;
        float v[kDsWidth];
        for (int c = 0; c < kDsWidth; ++c) {
            v[c] = bf16_to_f32(e[c]);
            ss += v[c] * v[c];
        }
        const float inv = 1.f / std::sqrt(ss / (float) kDsWidth + eps);
        for (int c = 0; c < kDsWidth; ++c) row[c] = v[c] * inv * embed_norm[c];
    }
}

// ---- GPU launchers: stubbed until the GPU phase ------------------------------------------------------------------------

#ifdef STRATA_DSPARK_GPU

// ---- the mix kernel (device) -------------------------------------------------------------------------------------------

namespace {
constexpr int kMixThreads = 256;
__device__ __forceinline__ float mix_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__global__ void __launch_bounds__(kMixThreads) dspark_mix_kernel(
    const float* __restrict__ tap, int64_t tap_stride, int rows, const float* __restrict__ alpha,
    const float* __restrict__ const* norm, float eps, float* __restrict__ out, int64_t out_stride,
    const int32_t* __restrict__ pos, float* __restrict__ fr, int fr_cap, int32_t* __restrict__ pos3) {
    const int r = blockIdx.x, j = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float red[kMixThreads / 32];
    float v[10];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int c = tid + i * kMixThreads;
        if (c >= kDsWidth) { v[i] = 0.f; continue; }
        float m = 0.f;
#pragma unroll
        for (int k = 0; k < kDsTargets; ++k)
            m += alpha[j * kDsTargets + k] * tap[(int64_t) k * tap_stride + (int64_t) r * kDsWidth + c];
        v[i] = m;
        ss += m * m;
    }
    // block reduction of ss in a fixed order (every thread gets the same sum)
    v[0] = mix_warp_sum(ss);
    const int w = tid >> 5, lane = tid & 31;
    if (lane == 0) red[w] = v[0];
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int t = 0; t < kMixThreads / 32; ++t) s += red[t];
    __syncthreads();
    const float inv = rsqrtf(s / (float) kDsWidth + eps);
    const int32_t p = pos[r];
    float* dst = j < kDsMixes - 1 ? out + j * out_stride + (int64_t) r * kDsWidth
                                  : fr + (int64_t) (p % fr_cap) * kDsWidth;
    const float* w_n = norm[j];
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int c = tid + i * kMixThreads;
        if (c < kDsWidth) dst[c] = v[i] * inv * w_n[c];
    }
    if (j == 0 && tid < 3) pos3[(int64_t) r * 3 + tid] = p;
}
} // namespace

bool dspark_mix(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a,
                float* out, int64_t out_stride, const int32_t* pos, float* fr, int fr_cap,
                int32_t* pos3, void* stream, std::string& err) {
    if (rows <= 0) { err = "dspark: mix with no rows"; return false; }
    // the norm pointer array and alpha must live on the device for the kernel
    if (!a.alpha || !a.norm[0]) { err = "dspark: mix args missing alpha/norm"; return false; }
    dspark_mix_kernel<<<dim3((unsigned) rows, (unsigned) kDsMixes), kMixThreads, 0, (hipStream_t) stream>>>(
        tap, tap_stride, rows, a.alpha, a.norm, a.eps, out, out_stride, pos, fr, fr_cap, pos3);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { err = "dspark: mix kernel failed: " + std::string(hipGetErrorString(e)); return false; }
    return true;
}

#else // the CPU build keeps the loud stub

bool dspark_mix(const float*, int64_t, int, const DsMixArgs&, float*, int64_t, const int32_t*,
                float*, int, int32_t*, void*, std::string& err) {
    err = "dspark: the mix GPU launcher arrives with the M3c GPU phase (CPU reference: dspark_mix_host)";
    return false;
}

#endif

bool dspark_block_inputs(const uint16_t*, const int32_t*, const float*, float, const float*, int,
                         float*, int32_t*, int32_t*, float*, const float*, int, float*,
                         const uint16_t*, uint16_t*, void*, std::string& err) {
    err = "dspark: the block-inputs GPU launcher arrives with the M3c GPU phase (CPU reference: dspark_block_inputs_host)";
    return false;
}

// ---- the head, screened ----------------------------------------------------------------------------------------

namespace {
float f16_bits_from_f32_local(float v) { // IEEE round-to-nearest-even (same converter as dspark.cpp)
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t e8 = (x >> 23) & 0xFFu;
    uint32_t man = x & 0x7FFFFFu;
    if (e8 == 0xFFu) return (uint16_t) (sign | 0x7C00u);
    int32_t e0 = (int32_t) e8 - 127 + 15;
    if (e0 >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e0 <= 0) {
        if (e0 < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e0);
        uint32_t sub = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return (uint16_t) (sign | sub);
    }
    uint32_t m10 = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u))) ++m10;
    if (m10 == 0x400u) { m10 = 0; ++e0; if (e0 >= 31) return (uint16_t) (sign | 0x7C00u); }
    return (uint16_t) (sign | ((uint32_t) e0 << 10) | (m10 & 0x3FFu));
}
float f32_from_f16_bits_local(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const int32_t exp = (h >> 10) & 31;
    const uint32_t man = h & 1023;
    uint32_t f;
    if (exp == 0) f = man == 0 ? sign : [&] {
        int e = -1; uint32_t m = man;
        while (!(m & 1024)) { m <<= 1; --e; }
        return sign | ((uint32_t) (127 - 14 + e) << 23) | ((m & 1023) << 13);
    }();
    else if (exp == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((uint32_t) (exp - 15 + 127) << 23) | (man << 13);
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}
// One Q8_0 row of n_blocks blocks by a q8_1 row: sum_b d80 * d81 * (codes . codes).
float q80_q81_dot(const uint8_t* w, const DsQ81* x, int n_blocks) {
    float s = 0.f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w + (size_t) b * 34;
        const float d80 = f32_from_f16_bits_local(*(const uint16_t*) blk);
        int sumi = 0;
        for (int l = 0; l < 32; ++l) sumi += (int) (int8_t) blk[2 + l] * (int) x[b].qs[l];
        s += d80 * f32_from_f16_bits_local(x[b].d) * (float) sumi;
    }
    return s;
}
} // namespace

void dspark_q81_quantize(const float* x, int n, DsQ81* out) {
    for (int b = 0; b < n / 32; ++b) {
        float m = 0.f;
        for (int l = 0; l < 32; ++l) m = std::max(m, std::fabs(x[b * 32 + l]));
        const float d = m / 127.f;
        out[b].d = f16_bits_from_f32_local(d);
        out[b].sum = 0;
        const float inv = m > 0.f ? 127.f / m : 0.f;
        for (int l = 0; l < 32; ++l) {
            float q = x[b * 32 + l] * inv;
            q = q < -127.f ? -127.f : (q > 127.f ? 127.f : q);
            out[b].qs[l] = (int8_t) std::nearbyint(q);
        }
    }
}

float dspark_head_logit_host(const uint8_t* head_row_q8, const uint8_t* fold_row_q8, float fold_b_v,
                             const DsQ81* h_row, const DsQ81* lat_row, float cap) {
    const float a = q80_q81_dot(head_row_q8, h_row, kDsWidth / 32);
    const float b = q80_q81_dot(fold_row_q8, lat_row, kDsRank / 32);
    const float x = (a + b + fold_b_v) / cap;
    return cap * std::tanh(x);
}

void dspark_head_exact_host(const uint8_t* head_q8, const uint8_t* fold_q8, const float* fold_b,
                            int64_t n_rows, const DsQ81* h_row, const DsQ81* lat_row, float cap,
                            int64_t* out_token, float* out_conf) {
    int64_t best = -1;
    float best_l = -1e30f;
    // first pass: the argmax (strictly greater keeps the lower token on ties)
    for (int64_t v = 0; v < n_rows; ++v) {
        const float l = dspark_head_logit_host(head_q8 + (size_t) v * (kDsWidth / 32) * 34,
                                               fold_q8 + (size_t) v * (kDsRank / 32) * 34,
                                               fold_b[v], h_row, lat_row, cap);
        if (l > best_l) { best_l = l; best = v; }
    }
    // second pass: the softmax probability of the pick over the exact logits
    float z = 0.f;
    for (int64_t v = 0; v < n_rows; ++v) {
        const float l = dspark_head_logit_host(head_q8 + (size_t) v * (kDsWidth / 32) * 34,
                                               fold_q8 + (size_t) v * (kDsRank / 32) * 34,
                                               fold_b[v], h_row, lat_row, cap);
        z += std::exp(l - best_l);
    }
    *out_token = best;
    *out_conf = 1.f / z;
}

void dspark_head_pick_host(const uint8_t* head_q8, const DsparkScreen& head_sc, const uint8_t* fold_q8,
                           const DsparkScreen& fold_sc, const float* fold_bp, int64_t n_rows,
                           const DsQ81* h_row, const DsQ81* lat_row, float cap,
                           float* approx_scr, int64_t* out_token, float* out_conf) {
    constexpr float kDelta = 5.0f;    // a row is rescored when within this of the best approximate
    constexpr int kMaxCand = 64;      // rows rescored exactly at most
    // The approximate score of every screen row: the head term against the head copy plus the fold
    // term against the fold copy, fold_bp added (screen row order).
    auto screen_score = [&](const DsparkScreen& sc, const DsQ81* x) {
        const int nb = sc.n_in / 32;
        std::vector<float> d8(nb), xsum(nb);
        for (int b = 0; b < nb; ++b) {
            int s = 0;
            for (int l = 0; l < 32; ++l) s += (int) x[b].qs[l];
            xsum[b] = (float) s;
            d8[b] = f32_from_f16_bits_local(x[b].d);
        }
        const uint32_t* words = (const uint32_t*) sc.bytes.data();
        const uint32_t* scales = words + (size_t) sc.tiles * (sc.n_in / 64) * 32 * 4;
        const int nw4 = sc.n_in / 64;
        std::vector<float> scores((size_t) sc.tiles * 32);
        for (int64_t row = 0; row < sc.tiles * 32; ++row) {
            const int64_t tile = row >> 5, lane = row & 31;
            float acc = 0.f;
            for (int w4 = 0; w4 < nw4; ++w4) {
                const uint32_t* wd = words + (((size_t) tile * nw4 + w4) * 32 + lane) * 4;
                const uint32_t s2 = scales[((size_t) tile * nw4 + w4) * 32 + lane];
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * w4 + h;
                    const float sg = f32_from_f16_bits_local((uint16_t) (h ? (s2 >> 16) : (s2 & 0xFFFF)));
                    float p = 0.f;
                    for (int c = 0; c < 2; ++c) {
                        const uint32_t v32 = wd[2 * h + c];
                        for (int ii = 0; ii < 4; ++ii)
                            for (int bb = 0; bb < 4; ++bb) {
                                const int j = c * 16 + 4 * ii + bb; // weight index within the group
                                p += (float) ((v32 >> (8 * bb + 2 * ii)) & 3) * (float) x[g].qs[j];
                            }
                    }
                    acc += sg * (d8[g] * p - 1.5f * d8[g] * xsum[g]);
                }
            }
            scores[row] = acc;
        }
        return scores;
    };
    const auto head_term = screen_score(head_sc, h_row);
    const auto fold_term = screen_score(fold_sc, lat_row);
    const int64_t rows_scr = head_sc.tiles * 32;
    for (int64_t r = 0; r < rows_scr; ++r) approx_scr[r] = head_term[r] + fold_term[r] + fold_bp[r];

    // The candidate set: rows within kDelta of the best approximate score, at most kMaxCand,
    // the strongest first (head_final's collect semantics; ties keep the lower token).
    float best_approx = -1e30f;
    for (int64_t r = 0; r < rows_scr; ++r) best_approx = std::max(best_approx, approx_scr[r]);
    std::vector<int64_t> cand;
    for (int64_t r = 0; r < rows_scr && (int) cand.size() < kMaxCand; ++r)
        if (approx_scr[r] >= best_approx - kDelta) cand.push_back(r);
    // Rescore exactly; the pick is the best exact logit, ties to the lower token.
    int64_t pick = -1;
    float pick_l = -1e30f;
    std::vector<float> ex(cand.size());
    for (size_t c = 0; c < cand.size(); ++c) {
        const int64_t tok = DsparkWeights::screen_token_of(cand[c], head_sc.tiles);
        if (tok >= n_rows) { ex[c] = -1e30f; continue; }
        ex[c] = dspark_head_logit_host(head_q8 + (size_t) tok * (kDsWidth / 32) * 34,
                                       fold_q8 + (size_t) tok * (kDsRank / 32) * 34,
                                       fold_bp[cand[c]], h_row, lat_row, cap);
        if (ex[c] > pick_l) { pick_l = ex[c]; pick = tok; }
    }
    *out_token = pick;
    // The confidence: softmax over the candidates' exact logits (the screening's partials stand in
    // for the rest on the GPU; the CPU reference uses the exact candidate distribution).
    float m = -1e30f;
    for (float e : ex) m = std::max(m, e);
    float z = 0.f;
    for (size_t c = 0; c < cand.size(); ++c)
        if (ex[c] > -1e29f) z += std::exp(ex[c] - m);
    *out_conf = z > 0.f ? std::exp(pick_l - m) / z : 1.f;
}

} // namespace strata::inkling2

// ---- the markov-context head's chain (the master's plain semantics) ----------------------------
// slot 0 passes the base logits through unbiased; per draft position i >= 1:
// w1prev[b][r] = w1[prev[b]][r]; dot[v] = sum_r w2[v][r] * w1prev[b][r]; col[b][v] = base[b][v] + dot[v];
// prev[b] = argmax_v col[b][v]. w1/w2 are [vocab][rank] row-major (rank contiguous).
__global__ void dspark_markov_gather_kernel(const uint16_t* __restrict__ w1_bf16,
                                            const int64_t* __restrict__ prev,
                                            float* __restrict__ w1prev, int rank) {
    const int b = blockIdx.y;
    const int64_t p = prev[b];
    if (p < 0) return;
    const uint16_t* src = w1_bf16 + (size_t) p * rank;
    float* dst = w1prev + (size_t) b * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        const uint32_t bits = (uint32_t) src[r] << 16;
        float f;
        memcpy(&f, &bits, 4);
        dst[r] = f;
    }
}

// one block per (vocab chunk, sequence): the dots, the base add, the chunk-local argmax
__global__ void dspark_markov_dot_kernel(const float* __restrict__ w2,
                                         const float* __restrict__ w1prev,
                                         const float* __restrict__ base,
                                         float* __restrict__ cols,
                                         float* __restrict__ chunk_best_val,
                                         int* __restrict__ chunk_best_idx,
                                         int rank, int n_vocab, int block_drafts, int pos_i) {
    const int vchunk = (int) blockIdx.x, b = (int) blockIdx.y;
    const int v = vchunk * blockDim.x + threadIdx.x;
    const int tok = b * block_drafts + pos_i;   // the current position's row
    __shared__ float best_val[32];
    __shared__ int best_idx[32];

    float local_best = -INFINITY;
    int local_idx = -1;
    if (v < n_vocab) {
        const float* w2row = w2 + (size_t) v * rank;
        const float* wp = w1prev + (size_t) b * rank;
        float dot = 0.f;
        for (int r = 0; r < rank; r += 4) {
            dot += w2row[r] * wp[r];
            if (r + 1 < rank) dot += w2row[r + 1] * wp[r + 1];
            if (r + 2 < rank) dot += w2row[r + 2] * wp[r + 2];
            if (r + 3 < rank) dot += w2row[r + 3] * wp[r + 3];
        }
        const float col = base[(size_t) tok * n_vocab + v] + dot;
        cols[(size_t) tok * n_vocab + v] = col;
        local_best = col;
        local_idx = v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, local_best, o);
        const int oi = __shfl_down_sync(0xffffffffu, local_idx, o);
        if (ov > local_best || (ov == local_best && oi < local_idx)) { local_best = ov; local_idx = oi; }
    }
    if ((threadIdx.x & 31) == 0) {
        best_val[threadIdx.x >> 5] = local_best;
        best_idx[threadIdx.x >> 5] = local_idx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = best_val[0];
        int bi = best_idx[0];
        for (int w = 1; w < (int)(blockDim.x + 31) / 32; ++w)
            if (best_val[w] > bv || (best_val[w] == bv && best_idx[w] < bi)) { bv = best_val[w]; bi = best_idx[w]; }
        chunk_best_val[(size_t) vchunk * gridDim.y + b] = bv;
        chunk_best_idx[(size_t) vchunk * gridDim.y + b] = bi;
    }
}

__global__ void dspark_markov_argmax_kernel(const float* __restrict__ chunk_best_val,
                                            const int* __restrict__ chunk_best_idx,
                                            int64_t* __restrict__ prev, int n_chunks) {
    const int b = (int) blockIdx.x;
    float bv = -INFINITY;
    int bi = -1;
    for (int c = 0; c < n_chunks; ++c) {
        const float v = chunk_best_val[(size_t) c * gridDim.x + b];
        const int idx = chunk_best_idx[(size_t) c * gridDim.x + b];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    prev[b] = bi;
}

bool dspark_markov_step_gpu(const uint16_t* w1_bf16, const float* w2, const float* base,
                            float* cols, int64_t* prev, float* w1prev, float* chunk_best_val,
                            int* chunk_best_idx, int64_t rank, int64_t n_vocab, int n_blocks,
                            int block_drafts, int pos_i, void* stream, std::string& err) {
    if (!w1_bf16 || !w2 || !base || !cols || !prev || !w1prev || !chunk_best_val || !chunk_best_idx) {
        err = "dspark: markov step args missing"; return false;
    }
    if (rank <= 0 || n_vocab <= 0 || n_blocks <= 0 || block_drafts <= 1 ||
        pos_i <= 0 || pos_i >= block_drafts) {
        err = "dspark: markov step dims degenerate"; return false;
    }
    hipStream_t st = (hipStream_t) stream;
    dspark_markov_gather_kernel<<<dim3(1, (unsigned) n_blocks), 256, 0, st>>>(w1_bf16, prev, w1prev, (int) rank);
    const int threads = 256;
    const int chunks = (int) ((n_vocab + threads - 1) / threads);
    dspark_markov_dot_kernel<<<dim3((unsigned) chunks, (unsigned) n_blocks), threads, 0, st>>>(
        w2, w1prev, base, cols, chunk_best_val, chunk_best_idx, (int) rank, (int) n_vocab, block_drafts, pos_i);
    dspark_markov_argmax_kernel<<<dim3((unsigned) n_blocks), 64, 0, st>>>(chunk_best_val, chunk_best_idx, prev, (int) chunks);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { err = "dspark: markov step kernel failed: " + std::string(hipGetErrorString(e)); return false; }
    return true;
}
