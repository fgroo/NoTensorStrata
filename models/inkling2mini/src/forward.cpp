// src/inkling2mini/forward.cpp - M2e slice 2: dense spine (RMS norm + projections via strata Gemm).
#include <chrono>
#include "inkling2mini_env.hpp"
#include "strata/inkling2/forward.hpp"
#include "strata/inkling2/model.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/inkling2_attn.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <memory>

#include "ggml.h"
#include "strata/inkling2/moe.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <hipblas/hipblas.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::inkling2 {
namespace {

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
    return true;
}

float* upload_f32(const void* host, size_t floats, void* stream) {
    float* d = nullptr;
    cudaMalloc(&d, floats * 4);
    cudaMemcpyAsync(d, host, floats * 4, cudaMemcpyHostToDevice, (cudaStream_t)stream);
    return d;
}
}  // namespace

// a dense.bin tensor dequantized to F32 (Pack::dense_f32: ggml's to_float) and uploaded, for the
// norms/taps and the f32 product path
float* upload_f32_tensor(const Pack& pack, const TensorRef& t, void* stream, std::string& err) {
    std::vector<float> f;
    if (!pack.dense_f32(t, f, err)) return nullptr;
    return upload_f32(f.data(), f.size(), stream);
}

bool load_quant_w(const Pack& pack, const TensorRef& t, int n_in, int n_out, QuantW* w, void* stream, std::string& err) {
    w->n_in = n_in; w->n_out = n_out; w->type = t.type;
    const size_t n = (size_t)n_in * n_out;
    if (t.numel() != n) { err = t.name + ": shape"; return false; }
    if (t.type != GGML_TYPE_F32 && t.type != GGML_TYPE_BF16 && t.type != GGML_TYPE_F16) {
        if (!kernels::native_mmvq_supported(t.type)) { err = t.name + ": type " + std::to_string(t.type) + " has no native_mmvq path"; return false; }
        if (t.dst_bytes != kernels::native_mmvq_weight_bytes(t.type, n_in, n_out)) { err = t.name + ": byte count does not match its type"; return false; }
        const std::string what = t.name + ": ";
        if (!ck(cudaMalloc(&w->data, t.dst_bytes), (what + "upload").c_str(), err)) return false;
        if (!ck(cudaMemcpyAsync(w->data, pack.dense_data(t), t.dst_bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream), (what + "copy").c_str(), err)) return false;
        return true;
    }
    // F32/BF16/F16: exact f32 rows
    std::vector<float> f;
    if (!pack.dense_f32(t, f, err)) return false;
    w->type = 0;
    const std::string what = t.name + ": ";
    if (!ck(cudaMalloc(&w->data, n * 4), (what + "upload").c_str(), err)) return false;
    if (!ck(cudaMemcpyAsync(w->data, f.data(), n * 4, cudaMemcpyHostToDevice, (cudaStream_t)stream), (what + "copy").c_str(), err)) return false;
    return true;
}

void free_quant_w(QuantW* w) {
    cudaFree(w->data);
    w->data = nullptr; w->type = 0; w->n_in = w->n_out = 0;
}

size_t forward_q8_bytes(int n_in, int rows) { return kernels::native_q8_1_bytes(n_in, rows); }

// native_mmvq takes an explicit stream: the null stream (the walk tests' and the chain's default)
// maps to one blocking stream of ours, which the legacy null stream synchronizes with implicitly
cudaStream_t explicit_stream(void* s) {
    if (s) return (cudaStream_t)s;
    static cudaStream_t own = nullptr;
    if (!own) cudaStreamCreate(&own);
    return own;
}

// y[n_out] = W . x in fp32: one block per output row
__global__ void gemv_f32_kernel(const float* __restrict__ x, const float* __restrict__ w, int n_in,
                                float* __restrict__ y) {
    __shared__ float red[8];
    const float* row = w + (size_t)blockIdx.x * n_in;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc = fmaf(x[i], row[i], acc);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int i = 0; i < 8; ++i) t += red[i]; y[blockIdx.x] = t; }
}

void forward_lin(const QuantW& w, const float* x, float* y, void* x_q8, void* stream) {
    if (w.type == 0) { gemv_f32_kernel<<<w.n_out, 256, 0, (cudaStream_t)stream>>>(x, (const float*)w.data, w.n_in, y); return; }
    cudaStream_t st = explicit_stream(stream);
    // STRATA_DECODE_MMQ=1: the decode's projections in the chunk's MMQ class (the unified-class
    // posture (c) — the boundary experiment's decode-side flip; measure the ms/token cost)
    // default ON: the unified-mmq posture (the decode's projections in the chunk's MMQ class —
    // the numerics-class switch across the chunk->decode boundary was the serve park's root cause;
    // the all-mmq generation is park-free, measured). STRATA_DECODE_MMQ=0 opts out (the native
    // class trajectory, for gold bit-fidelity work).
    static const bool dec_mmq = [] {
        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DECODE_MMQ", "STRATA_DECODE_MMQ");
        return !e || e[0] != '0';
    }();
    if (dec_mmq && strata::prefill::mmq::supported(w.type) && strata::prefill::mmq::fits(w.type, w.n_out)) {
        static strata::prefill::mmq::Context ctx;
        static float* mmq_xq = nullptr;          // the MMQ-layout activation row (<= 3072 cols)
        static int32_t* mmq_bounds = nullptr;    // {0, 1}
        static int32_t* mmq_ident = nullptr;     // {0}
        if (!mmq_xq) {
            cudaMalloc(&mmq_xq, 16 * 1024);
            cudaMalloc(&mmq_bounds, 8);
            cudaMalloc(&mmq_ident, 4);
            const int32_t b[2] = {0, 1}, id[1] = {0};
            cudaMemcpy(mmq_bounds, b, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(mmq_ident, id, 4, cudaMemcpyHostToDevice);
        }
        strata::prefill::mmq::quantize(x, nullptr, mmq_xq, w.type, w.n_in, w.n_in, 1, st);
        strata::prefill::mmq::Product p;
        p.w = w.data; p.type = w.type; p.w_rows = w.n_out; p.w_cols = w.n_in; p.expert_bytes = 0;
        p.n = 1; p.xq = mmq_xq; p.bounds = mmq_bounds; p.ids = mmq_ident;
        p.total_rows = 1; p.max_rows = 1; p.dst = y; p.ld_dst = w.n_out;
        ctx.run(p, st);
        return;
    }
    kernels::native_quantize_q8_1(x, x_q8, w.n_in, 1, st);
    kernels::native_mmvq(w.type, w.data, x_q8, y, w.n_in, w.n_out, 1, st);
}

void forward_lin_rows(const QuantW& w, const float* x, int rows, float* y, void* x_q8, void* stream) {
    if (w.type == 0) {
        for (int r = 0; r < rows; ++r) gemv_f32_kernel<<<w.n_out, 256, 0, (cudaStream_t)stream>>>(x + (size_t)r * w.n_in, (const float*)w.data, w.n_in, y + (size_t)r * w.n_out);
        return;
    }
    cudaStream_t st = explicit_stream(stream);
    kernels::native_quantize_q8_1(x, x_q8, w.n_in, rows, st);
    kernels::native_mmvq(w.type, w.data, x_q8, y, w.n_in, w.n_out, rows, st);
}

// RMS norm: out = x * rsqrt(mean(x^2) + eps) * w, one 256-thread block per row.
__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                uint16_t* __restrict__ out_bf16, int E, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * E;
    float acc = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) acc += xr[i] * xr[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = red[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(red[0] / (float)E + eps);
    float* orow = out + (size_t)row * E;
    uint16_t* brow = (uint16_t*)out_bf16 + (size_t)row * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = xr[i] * inv * w[i];
        if (orow) orow[i] = v;
        if (brow) brow[i] = strata::kernels::bf16_from_f32(v);
    }
}

struct DensePlan {
    strata::prefill::Gemm gemm;     // the experts' bf16 Gemm (moe.cpp)
};

// forward_dense_visit0's scratch (the walk tests' single-row path): the normed rows and their Q8_1
namespace {
int plan_cap = 0;
float* plan_normed_f32 = nullptr;    // [3][rows][E]
uint16_t* plan_normed_bf16 = nullptr;
float* plan_hid_dev = nullptr;
uint8_t* plan_q8 = nullptr;
}

void dense_gemm_bf16(DensePlan* plan, const uint16_t* x, const uint16_t* w, float* y,
                     int64_t T, int64_t N, int64_t K) {
    plan->gemm.bf16(x, w, y, T, N, K);
}

DensePlan* dense_plan_create(void* stream, std::string& err) {
    DensePlan* p = new DensePlan();
    if (!p->gemm.init(stream, 1 << 22, err)) { delete p; return nullptr; }
    return p;
}

void dense_plan_free(DensePlan* plan) { delete plan; }

bool load_dense_attn(const Pack& pack, int layer, DenseAttnWeights* w, void* stream, std::string& err) {
    const int E = pack.geo().n_embd;
    w->n_embd = E;
    w->rms_eps = pack.geo().rms_eps;
    const bool full_layer = (layer % 6 == 5);
    const std::string b = "blk." + std::to_string(layer) + ".";
    const char* norm_q_name = full_layer ? "attn_q_inp_norm.weight" : "attn_norm.weight";
    const char* norm_kv_name = full_layer ? "attn_k_inp_norm.weight" : "attn_norm.weight";
    const char* norm_vv_name = full_layer ? "attn_v_inp_norm.weight" : "attn_norm.weight";
    struct Spec { QuantW* dst; const char* name; int rows; };
    const Spec specs[] = {
        {&w->proj_q, "attn_q.weight", 3072}, {&w->proj_k, "attn_k.weight", 1024},
        {&w->proj_v, "attn_v.weight", 1024}, {&w->proj_rel, "attn_rel.weight", 384},
        {&w->proj_gate, "attn_gate.weight", 3072}, {&w->proj_sink, "attn_sink_proj.weight", 24},
    };
    for (const auto& sp : specs) {
        const TensorRef* t = pack.find(b + sp.name);
        if (!t || t->ne[0] != (uint64_t)E || t->ne[1] != (uint64_t)sp.rows) { err = std::string(sp.name) + ": wrong shape"; return false; }
        if (!load_quant_w(pack, *t, E, sp.rows, sp.dst, stream, err)) return false;
    }
    const char* norms[] = {norm_q_name, norm_kv_name, norm_vv_name};
    float** ndst[] = {&w->norm_q, &w->norm_k, &w->norm_v};
    for (int i = 0; i < 3; ++i) {
        const TensorRef* t = pack.find(b + norms[i]);
        if (!t || t->ne[0] != (uint64_t)E) { err = std::string(norms[i]) + ": wrong shape"; return false; }
        *ndst[i] = upload_f32_tensor(pack, *t, stream, err);
        if (!*ndst[i]) return false;
    }
    struct F32Spec { float** dst; const char* name; size_t n; };
    const F32Spec fspecs[] = {
        {&w->taps_k, "attn_k_conv.weight", 1024 * 4}, {&w->taps_v, "attn_v_conv.weight", 1024 * 4},
        {&w->q_clip, "attn_q_clip.weight", 24 * 128}, {&w->rel_clip, "attn_rel_clip.weight", 24 * 16},
    };
    for (const auto& sp : fspecs) {
        const TensorRef* t = pack.find(b + sp.name);
        if (!t || t->numel() != sp.n) { err = std::string(sp.name) + ": wrong shape"; return false; }
        *sp.dst = upload_f32_tensor(pack, *t, stream, err);
        if (!*sp.dst) return false;
    }
    w->n_res_q = 0;
    if (const TensorRef* t = pack.find(b + "attn_res_query.weight")) {
        if (t->ne[0] != (uint64_t)E || t->ne.size() > 2 || (t->ne.size() == 2 && t->ne[1] != 1 && t->ne[1] != 3)) { err = "attn_res_query: wrong shape"; return false; }
        w->res_query = upload_f32_tensor(pack, *t, stream, err);
        if (!w->res_query) return false;
        w->n_res_q = t->ne.size() == 2 ? (int)t->ne[1] : 1;
    }
    if (full_layer) {
        const TensorRef* tk = pack.find(b + "attn_k_conv_proj.weight");
        const TensorRef* tv = pack.find(b + "attn_v_conv_proj.weight");
        if (!tk || !tv || tk->ne[0] != (uint64_t)E || tk->ne[1] != 32 || tv->ne[0] != (uint64_t)E || tv->ne[1] != 32) { err = "conv_proj shape"; return false; }
        if (!load_quant_w(pack, *tk, E, 32, &w->proj_k_conv, stream, err)) return false;
        if (!load_quant_w(pack, *tv, E, 32, &w->proj_v_conv, stream, err)) return false;
    }
    return true;
}

void free_dense_attn(DenseAttnWeights* w) {
    free_quant_w(&w->proj_q); free_quant_w(&w->proj_k); free_quant_w(&w->proj_v);
    free_quant_w(&w->proj_rel); free_quant_w(&w->proj_gate); free_quant_w(&w->proj_sink);
    free_quant_w(&w->proj_k_conv); free_quant_w(&w->proj_v_conv);
    cudaFree(w->norm_q); cudaFree(w->norm_k); cudaFree(w->norm_v); cudaFree(w->res_query);
    cudaFree(w->taps_k); cudaFree(w->taps_v); cudaFree(w->q_clip); cudaFree(w->rel_clip);
    std::memset(w, 0, sizeof(*w));
}

bool load_router(const Pack& pack, int layer, RouterWeights* r, void* stream, std::string& err) {
    const int E = pack.geo().n_embd;
    r->n_embd = E;
    r->n_expert = pack.geo().n_expert;
    r->n_used = pack.geo().n_used;
    r->expert_scale = 8.0f;
    const TensorRef* tw = pack.find("blk." + std::to_string(layer) + ".ffn_gate_inp.weight");
    const TensorRef* tb = pack.find("blk." + std::to_string(layer) + ".exp_probs_b.bias");
    if (!tw || tw->ne[0] != (uint64_t)E || tw->ne[1] != (uint64_t)r->n_expert) { err = "ffn_gate_inp: wrong shape"; return false; }
    if (!tb || tb->ne[0] != (uint64_t)r->n_expert) { err = "exp_probs_b.bias: wrong shape"; return false; }
    r->w = upload_f32_tensor(pack, *tw, stream, err);
    if (!r->w) return false;
    r->bias = upload_f32_tensor(pack, *tb, stream, err);
    return r->w && r->bias;
}

void free_router(RouterWeights* r) {
    cudaFree(r->w); cudaFree(r->bias);
    std::memset(r, 0, sizeof(*r));
}

// one block of n_expert threads: sigmoid, biased selection score, top-k (k <= n_expert),
// normalised unbiased weights (basalt router_select_token)
__global__ void router_select_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                     int n_expert, int k, float scale,
                                     int32_t* __restrict__ ids, float* __restrict__ weights) {
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5, nw = n_expert >> 5;
    const float s = 1.0f / (1.0f + expf(-logits[e]));
    const float b = s + bias[e];
    __shared__ float sel[16];
    __shared__ int seln;
    if (e == 0) seln = 0;
    __syncthreads();
    // n_expert=128, k=8: every expert is a candidate; rank by (b, tie: lower id)
    const int i = atomicAdd(&seln, 1);
    __syncthreads();
    int rank = 0;
    // serial ranking in shared would need the values; with one block of 128 use a simple
    // selection: each thread computes its rank by comparing against all via shared array
    __shared__ float allb[128];
    allb[e] = b;
    __syncthreads();
    for (int j = 0; j < n_expert; ++j) rank += (allb[j] > b) | ((allb[j] == b) & (j < e));
    if (rank < k) {
        sel[rank] = s;
        ids[rank] = e;
    }
    __syncthreads();
    if (e == 0) {
        float sum = 0.f;
        for (int r2 = 0; r2 < k; ++r2) sum += sel[r2];
        const float denom = sum + 1e-20f;
        for (int r2 = 0; r2 < k; ++r2) weights[r2] = sel[r2] / denom * scale;
    }
    (void)lane; (void)warp; (void)nw; (void)i;
}

bool forward_router(const RouterWeights& r, const float* x_dev, int32_t* ids, float* weights,
                     float* logits_scratch, DensePlan* plan, void* stream, std::string& err) {
    (void)plan;
    gemv_f32_kernel<<<r.n_expert, 256, 0, (cudaStream_t)stream>>>(x_dev, r.w, r.n_embd, logits_scratch);
    router_select_kernel<<<1, r.n_expert, 0, (cudaStream_t)stream>>>(
        logits_scratch, r.bias, r.n_expert, r.n_used, r.expert_scale, ids, weights);
    if (cudaGetLastError() != cudaSuccess) { err = "router launch"; return false; }
    return true;
}

bool load_ctrl(const Pack& pack, int layer, CtrlWeights* w, void* stream, std::string& err) {
    const int E = pack.geo().n_embd;
    w->n_embd = E;
    w->rank = 64;
    static const char* streams[] = {"attn", "k", "v", "mlp"};
    for (int st = 0; st < CtrlWeights::STREAMS; ++st) {
        const std::string base = "blk." + std::to_string(layer) + ".loop_" + streams[st] + "_";
        const TensorRef* td = pack.find(base + "down.weight");
        const TensorRef* tg = pack.find(base + "gain.weight");
        const TensorRef* tf = pack.find(base + "forget.weight");
        if (!td || !tg || !tf) { err = base + ": missing"; return false; }
        if (td->ne[0] != (uint64_t)2 * E || td->ne[1] != (uint64_t)w->rank ||
            tg->ne[0] != (uint64_t)w->rank || tf->ne[0] != (uint64_t)w->rank) { err = base + ": wrong shape"; return false; }
        w->down[st] = upload_f32_tensor(pack, *td, stream, err);
        if (!w->down[st]) return false;
        // gain/forget: rows of rank (ne0 = rank is the fastest dimension, so the bytes are [E][rank]
        // already - one output channel's rank inputs contiguous)
        w->gain[st] = upload_f32_tensor(pack, *tg, stream, err);
        w->forget[st] = upload_f32_tensor(pack, *tf, stream, err);
        if (!w->gain[st] || !w->forget[st]) return false;
    }
    return true;
}

void free_ctrl(CtrlWeights* w) {
    for (int i = 0; i < CtrlWeights::STREAMS; ++i) { cudaFree(w->down[i]); cudaFree(w->gain[i]); cudaFree(w->forget[i]); }
    std::memset(w, 0, sizeof(*w));
}

// The loop controller of a visit's streams, batched: the three numeric phases of the first form (the input
// norms, the rank-64 reduction, the gain/forget products, the blend with the weighted norm), each in ONE launch
// for every stream of the call, every output value from the same operations in the same order as before
// (ctrl-test holds the single-stream form, the chain gold the visit).
constexpr int CTRL_STREAMS = 3;   // the attention input's streams; the MLP input runs as a call of one
constexpr int CTRL_RANK = 64;
struct CtrlBatch { const float* x[CTRL_STREAMS]; const float* w[CTRL_STREAMS]; const float* w2[CTRL_STREAMS]; float* y[CTRL_STREAMS]; };

// The input norms and the rank-64 reduction in one kernel, one pass: block (stream j, rank row) walks
// dest and msg once (their sums of squares and its row's two raw dots together; warp trees, one barrier),
// thread 0 forms the two unweighted RMS norms and scales the dots with them - the controller's pair products
// up to the order of two multiplications.
__global__ void ctrl_rank_kernel(const float* __restrict__ dest, ptrdiff_t dstride, const float* __restrict__ msg, ptrdiff_t mstride,
                                 CtrlBatch b, int E, float eps) {
    const int j = blockIdx.x / CTRL_RANK, row = blockIdx.x % CTRL_RANK;
    dest += (size_t)j * dstride; msg += (size_t)j * mstride;
    __shared__ float part[8][4];
    const float* wd = b.w[j] + (size_t)row * 2 * E;
    const float* wm = wd + E;
    float pd = 0.f, pm = 0.f, acc = 0.f, acc_m = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float d = dest[i], m = msg[i];
        pd = fmaf(d, d, pd);
        pm = fmaf(m, m, pm);
        acc = fmaf(d, wd[i], acc);
        acc_m = fmaf(m, wm[i], acc_m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        pd += __shfl_xor_sync(0xffffffffu, pd, o);
        pm += __shfl_xor_sync(0xffffffffu, pm, o);
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
        acc_m += __shfl_xor_sync(0xffffffffu, acc_m, o);
    }
    if ((threadIdx.x & 31) == 0) {
        const int w = threadIdx.x >> 5;
        part[w][0] = pd; part[w][1] = pm; part[w][2] = acc; part[w][3] = acc_m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sd = 0.f, sm = 0.f, t = 0.f, t_m = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { sd += part[k][0]; sm += part[k][1]; t += part[k][2]; t_m += part[k][3]; }
        const float inv_d = 1.0f / sqrtf(sd / (float)E + eps), inv_m = 1.0f / sqrtf(sm / (float)E + eps);
        b.y[j][row] = inv_d * t + inv_m * t_m;
    }
}

// y[j][row] = W[j] . x[j] in fp32, gemv_f32_kernel's operations and order, for every stream in one launch:
// block (j, row); with two matrices a block below `split` takes w, one at or above it w2 (row - split)
__global__ void gemv_batch_kernel(CtrlBatch b, int n_in, int rows_per_stream, int split) {
    __shared__ float red[8];
    if (threadIdx.x < 8) red[threadIdx.x] = 0.f;     // warps beyond the block's width stay 0
    __syncthreads();
    const int j = blockIdx.x / rows_per_stream;
    int row = blockIdx.x % rows_per_stream;
    const float* wr;
    if (split > 0 && row >= split) { wr = b.w2[j] + (size_t)(row - split) * n_in; } else { wr = b.w[j] + (size_t)row * n_in; }
    const float* x = b.x[j];
    float acc = 0.f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc = fmaf(x[i], wr[i], acc);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        b.y[j][row] = t;
    }
}

// the blend + RMS norm (weighted): one block per stream; gf = [gain | forget] of the stream
struct CtrlNorms { const float* n[CTRL_STREAMS]; };
__global__ void ctrl_blend_kernel(const float* __restrict__ gf, const float* __restrict__ dest, ptrdiff_t dstride,
                                  const float* __restrict__ msg, ptrdiff_t mstride, CtrlNorms nm,
                                  float* __restrict__ out, ptrdiff_t ostride, int E, float eps) {
    const int j = blockIdx.x;
    const float* __restrict__ norm = nm.n[j];
    dest += (size_t)j * dstride; msg += (size_t)j * mstride; out += (size_t)j * ostride;
    const float* gain = gf + (size_t)j * 2 * E;
    const float* forget = gain + E;
    __shared__ float red;
    float part = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float g = tanhf(gain[i]), f = tanhf(forget[i]);
        const float y = (1.f - f) * dest[i] + g * msg[i];
        part = fmaf(y, y, part);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    __shared__ float warp[8];
    if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += warp[i];
        red = 1.0f / sqrtf(t / (float)E + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float g = tanhf(gain[i]), f = tanhf(forget[i]);
        out[i] = ((1.f - f) * dest[i] + g * msg[i]) * red * norm[i];
    }
}

// The chunked path's controller: the same three launches with a token dimension - blockIdx.y = t.
// dest/msg rows: [T][dstride_chunk floats] (the chunk's mix/msg buffers); the three output streams go
// to three separate [T][E] buffers (out0/out1/out2).
__global__ void ctrl_rank_chunk_kernel(const float* __restrict__ dest, int dstride_chunk, int drow,
                                       const float* __restrict__ msg, int mstride_chunk,
                                       CtrlBatch b, int E, float eps) {
    const int j = blockIdx.x / CTRL_RANK, row = blockIdx.x % CTRL_RANK, t = blockIdx.y;
    dest += (size_t)t * dstride_chunk + (size_t)j * drow;
    msg += (size_t)t * mstride_chunk + (size_t)j * E;
    b.y[j] += (size_t)t * CTRL_RANK;              // the rank rows [3][T][rank]
    __shared__ float part[8][4];
    const float* wd = b.w[j] + (size_t)row * 2 * E;
    const float* wm = wd + E;
    float pd = 0.f, pm = 0.f, acc = 0.f, acc_m = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float d = dest[i], m = msg[i];
        pd = fmaf(d, d, pd);
        pm = fmaf(m, m, pm);
        acc = fmaf(d, wd[i], acc);
        acc_m = fmaf(m, wm[i], acc_m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        pd += __shfl_xor_sync(0xffffffffu, pd, o);
        pm += __shfl_xor_sync(0xffffffffu, pm, o);
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
        acc_m += __shfl_xor_sync(0xffffffffu, acc_m, o);
    }
    if ((threadIdx.x & 31) == 0) {
        const int w = threadIdx.x >> 5;
        part[w][0] = pd; part[w][1] = pm; part[w][2] = acc; part[w][3] = acc_m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sd = 0.f, sm = 0.f, t = 0.f, t_m = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { sd += part[k][0]; sm += part[k][1]; t += part[k][2]; t_m += part[k][3]; }
        const float inv_d = 1.0f / sqrtf(sd / (float)E + eps), inv_m = 1.0f / sqrtf(sm / (float)E + eps);
        b.y[j][row] = inv_d * t + inv_m * t_m;
    }
}

// the chunked blend reads gf rows [T][3][2E]; the sgemm path fills them [T][3][2E] - aligned

// The ctrl sgemm path's helpers: the gain/forget products and the two W_down half-products are
// plain sgemms; the rank's unit-RMS scalars vary per (stream, token), so they ride neither alpha
// nor beta - one small kernel produces them, one folds them into the rank rows.
__global__ void ctrl_rms_scalars_kernel(const float* __restrict__ dest, int dstride_chunk, int drow,
                                        const float* __restrict__ msg, int mstride_chunk,
                                        float* __restrict__ scalars, int E) {
    const int j = blockIdx.x, t = blockIdx.y;
    const float* dp = dest + (size_t)t * dstride_chunk + (size_t)j * drow;
    const float* mp = msg + (size_t)t * mstride_chunk + (size_t)j * E;
    float sd = 0.f, sm = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        sd = fmaf(dp[i], dp[i], sd);
        sm = fmaf(mp[i], mp[i], sm);
    }
    __shared__ float rd[8], rm[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sd += __shfl_xor_sync(0xffffffffu, sd, o); sm += __shfl_xor_sync(0xffffffffu, sm, o); }
    if ((threadIdx.x & 31) == 0) { rd[threadIdx.x >> 5] = sd; rm[threadIdx.x >> 5] = sm; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ad = 0.f, am = 0.f;
        for (int k = 0; k < 8; ++k) { ad += rd[k]; am += rm[k]; }
        scalars[((size_t)j * gridDim.y + t) * 2] = 1.0f / sqrtf(ad / (float)E + 1e-6f);
        scalars[((size_t)j * gridDim.y + t) * 2 + 1] = 1.0f / sqrtf(am / (float)E + 1e-6f);
    }
}

__global__ void ctrl_rank_fold_kernel(const float* __restrict__ p1, const float* __restrict__ p2,
                                      const float* __restrict__ scalars, float* __restrict__ rank, int n) {
    // n = n_streams * T * CTRL_RANK, laid out [j][t][r]; the scalars are [j][t][2]
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = i % CTRL_RANK, jt = i / CTRL_RANK;
    const float id = scalars[jt * 2], im = scalars[jt * 2 + 1];
    rank[i] = id * p1[i] + im * p2[i];
    (void) r;
}

// a process-wide hipblas handle for the f32 chunk sgemms (rocBLAS reads each weight once per call)
static hipblasHandle_t blas_handle() {
    static hipblasHandle_t h = [] { hipblasHandle_t hh = nullptr; hipblasCreate(&hh); return hh; }();
    return h;
}

__global__ void ctrl_blend_chunk_kernel(const float* __restrict__ gf, const float* __restrict__ dest, int dstride_chunk, int drow,
                                        const float* __restrict__ msg, int mstride_chunk, CtrlNorms nm,
                                        float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
                                        int E, float eps) {
    const int j = blockIdx.x, t = blockIdx.y;
    const float* __restrict__ norm = nm.n[j];
    dest += (size_t)t * dstride_chunk + (size_t)j * drow;
    msg += (size_t)t * mstride_chunk + (size_t)j * E;
    const float* gain = gf + ((size_t)j * gridDim.y + t) * 2 * E;
    const float* forget = gain + E;
    float* out = j == 0 ? out0 : j == 1 ? out1 : out2;
    out += (size_t)t * E;
    __shared__ float red;
    float part = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float g = tanhf(gain[i]), f = tanhf(forget[i]);
        const float y = (1.f - f) * dest[i] + g * msg[i];
        part = fmaf(y, y, part);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    __shared__ float warp[8];
    if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tt = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tt += warp[i];
        red = 1.0f / sqrtf(tt / (float)E + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float g = tanhf(gain[i]), f = tanhf(forget[i]);
        out[i] = ((1.f - f) * dest[i] + g * msg[i]) * red * norm[i];
    }
}

/// Bytes of the controller scratch (ctrl_scratch_bytes()): rank [CTRL_STREAMS][CTRL_RANK], gf [CTRL_STREAMS][2E].
size_t ctrl_scratch_bytes(int E) { return (size_t)CTRL_STREAMS * (2 * (size_t)E + CTRL_RANK) * 4; }

namespace {
// one controller call over the streams idx[0..n) in three launches
bool ctrl_run(const CtrlWeights& w, const int* idx, int n, const float* dest, ptrdiff_t dstride, const float* msg, ptrdiff_t mstride,
              const float* const* norms, float* out, ptrdiff_t ostride, float* scratch, void* stream_, std::string& err) {
    const int E = w.n_embd;
    if (w.rank != CTRL_RANK) { err = "controller rank"; return false; }
    cudaStream_t st = (cudaStream_t)stream_;
    float* rank = scratch;                                   // [CTRL_STREAMS][CTRL_RANK]
    float* gf = rank + (size_t)CTRL_STREAMS * CTRL_RANK;    // [CTRL_STREAMS][2E]
    // the streams beyond n (the argument arrays hold n) take stream idx[0]'s weights and norm 0: no block of
    // the launches below reads them
    CtrlBatch b{};
    for (int j = 0; j < CTRL_STREAMS; ++j) {
        const int sj = idx[j < n ? j : 0];
        b.w[j] = w.down[sj]; b.y[j] = rank + (size_t)j * CTRL_RANK;
    }
    ctrl_rank_kernel<<<n * CTRL_RANK, 256, 0, st>>>(dest, dstride, msg, mstride, b, E, 1e-6f);
    for (int j = 0; j < CTRL_STREAMS; ++j) {
        const int sj = idx[j < n ? j : 0];
        b.x[j] = rank + (size_t)j * CTRL_RANK; b.w[j] = w.gain[sj]; b.w2[j] = w.forget[sj]; b.y[j] = gf + (size_t)j * 2 * E;
    }
    gemv_batch_kernel<<<n * 2 * E, 64, 0, st>>>(b, CTRL_RANK, 2 * E, E);
    CtrlNorms nm{};
    for (int j = 0; j < CTRL_STREAMS; ++j) nm.n[j] = norms[j < n ? j : 0];
    ctrl_blend_kernel<<<n, 256, 0, st>>>(gf, dest, dstride, msg, mstride, nm, out, ostride, E, 1e-6f);
    return ck(cudaGetLastError(), "controller launch", err);
}
}  // namespace

bool forward_controller(const CtrlWeights& w, int stream, const float* dest, const float* msg,
                         const float* norm, float* out, float* scratch, DensePlan* plan,
                         void* stream_, std::string& err) {
    (void)plan;
    return ctrl_run(w, &stream, 1, dest, 0, msg, 0, &norm, out, 0, scratch, stream_, err);
}

/// The attention input's three streams (q, k, v) of a visit with messages, in one call - on every layer,
/// sliding-window ones included (their K and V come from streams 1 and 2 as well; only the pre-loop pass
/// shares one normed row). Stream j takes dest row j (E apart on full-attention layers, the same row
/// otherwise), msg row j, norms[j], and writes out row j.
// the chunked controller over T tokens: the dest/msg rows in the chunk buffers (per-token stride 4E
// for the q/k/v stream triples... the caller passes the actual strides), the three output streams to
// three separate [T][E] buffers. The ranks/gf live in one scratch per stream-pair (all tokens).
bool ctrl_run_chunk(const CtrlWeights& w, const int* idx, int n_streams, const float* dest,
                    int dstride_chunk, int drow, const float* msg, int mstride_chunk,
                    const float* const norms[3], float* out0, float* out1, float* out2, int T,
                    float* rank_rows, float* gf_rows, float* scalars_rows, void* stream_, std::string& err) {
    const int E = w.n_embd;
    if (w.rank != CTRL_RANK) { err = "controller rank"; return false; }
    cudaStream_t st = (cudaStream_t)stream_;
    (void) err;
    static const bool sub = INKLING2MINI_GETENV("STRATA_INKLING2MINI_CTRL_SUB", "STRATA_INKLING_CTRL_SUB") != nullptr;
    static cudaEvent_t sub_ev[4] = {};
    if (sub && !sub_ev[0]) for (auto& e : sub_ev) cudaEventCreate(&e);
    if (sub) cudaEventRecord(sub_ev[0], st);
    // the rank's unit-RMS scalars (per stream and token), then the two W_down half-products as
    // sgemms - W_down is [CTRL_RANK, 2E] f32, the halves read through lda=2E with no activation copy
    ctrl_rms_scalars_kernel<<<dim3(n_streams, (unsigned)T), 256, 0, st>>>(dest, dstride_chunk, drow,
                                                                          msg, mstride_chunk, scalars_rows, E);
    hipblasHandle_t bh = blas_handle();
    if (hipblasSetStream(bh, (hipStream_t)st) != HIPBLAS_STATUS_SUCCESS) { err = "ctrl sgemm stream"; return false; }
    const float one = 1.0f, zero = 0.0f;
    for (int j = 0; j < n_streams; ++j) {
        float* rc = rank_rows + (size_t)j * T * CTRL_RANK;
        float* p2 = gf_rows + (size_t)j * T * 2 * E;   // the fold's P2 temp; the gf sgemms overwrite it after
        if (hipblasSgemm(bh, HIPBLAS_OP_T, HIPBLAS_OP_N, CTRL_RANK, T, E,
                         &one, w.down[idx[j]], 2 * E, dest + (ptrdiff_t)j * drow, dstride_chunk,
                         &zero, rc, CTRL_RANK) != HIPBLAS_STATUS_SUCCESS ||
            hipblasSgemm(bh, HIPBLAS_OP_T, HIPBLAS_OP_N, CTRL_RANK, T, E,
                         &one, w.down[idx[j]] + E, 2 * E, msg + (ptrdiff_t)j * E, mstride_chunk,
                         &zero, p2, CTRL_RANK) != HIPBLAS_STATUS_SUCCESS) { err = "ctrl rank sgemm"; return false; }
    }
    ctrl_rank_fold_kernel<<<(unsigned)((n_streams * T * CTRL_RANK + 255) / 256), 256, 0, st>>>(
        rank_rows, gf_rows, scalars_rows, rank_rows, n_streams * T * CTRL_RANK);
    if (sub) cudaEventRecord(sub_ev[1], st);
    // the gain/forget products: two [E, rank] sgemms per stream into one [T, 2E] row
    // (ldc = 2E: gain in the first half, forget in the second - what the blend reads)
    for (int j = 0; j < n_streams; ++j) {
        const float* rj = rank_rows + (size_t)j * T * CTRL_RANK;
        float* gfj = gf_rows + (size_t)j * T * 2 * E;
        if (hipblasSgemm(bh, HIPBLAS_OP_T, HIPBLAS_OP_N, E, T, CTRL_RANK,
                         &one, w.gain[idx[j]], CTRL_RANK, rj, CTRL_RANK,
                         &zero, gfj, 2 * E) != HIPBLAS_STATUS_SUCCESS ||
            hipblasSgemm(bh, HIPBLAS_OP_T, HIPBLAS_OP_N, E, T, CTRL_RANK,
                         &one, w.forget[idx[j]], CTRL_RANK, rj, CTRL_RANK,
                         &zero, gfj + E, 2 * E) != HIPBLAS_STATUS_SUCCESS) { err = "ctrl gf sgemm"; return false; }
    }
    if (sub) cudaEventRecord(sub_ev[2], st);
    CtrlNorms nm{};
    for (int j = 0; j < n_streams; ++j) nm.n[j] = norms[j];
    const dim3 grid_blend(n_streams, (unsigned)T);
    ctrl_blend_chunk_kernel<<<grid_blend, 256, 0, st>>>(gf_rows, dest, dstride_chunk, drow, msg, mstride_chunk, nm,
                                                        out0, out1, out2, E, 1e-6f);
    if (sub) {
        cudaEventRecord(sub_ev[3], st);
        cudaEventSynchronize(sub_ev[3]);
        float a = 0, g = 0, bl = 0;
        cudaEventElapsedTime(&a, sub_ev[0], sub_ev[1]);
        cudaEventElapsedTime(&g, sub_ev[1], sub_ev[2]);
        cudaEventElapsedTime(&bl, sub_ev[2], sub_ev[3]);
        std::fprintf(stderr, "[ctrlsub] rank %.3f gf_gemv %.3f blend %.3f\n", a, g, bl);
    }
    return ck(cudaGetLastError(), "chunk controller launch", err);
}

bool forward_controller3(const CtrlWeights& w, const float* dest, const float* msg, const float* const norms[3],
                         float* out, bool full, float* scratch, void* stream_, std::string& err, int ostride) {
    static const int idx[CTRL_STREAMS] = {0, 1, 2};
    return ctrl_run(w, idx, CTRL_STREAMS, dest, full ? w.n_embd : 0, msg, w.n_embd, norms, out,
                    ostride > 0 ? ostride : w.n_embd, scratch, stream_, err);
}

bool load_post_attn(const Pack& pack, int layer, PostAttnWeights* w, void* stream, std::string& err) {
    const int E = pack.geo().n_embd;
    w->n_embd = E;
    w->rms_eps = pack.geo().rms_eps;
    {
        const TensorRef* t = pack.find("blk." + std::to_string(layer) + ".attn_output.weight");
        if (!t || t->ne[0] != (uint64_t)3072 || t->ne[1] != (uint64_t)E) { err = "attn_output: wrong shape"; return false; }
        if (!load_quant_w(pack, *t, 3072, E, &w->proj_out, stream, err)) return false;
    }
    const TensorRef* rtaps = pack.find("blk." + std::to_string(layer) + ".attn_post_conv.weight");
    if (!rtaps || rtaps->ne[0] != 4 || rtaps->ne[1] != (uint64_t)E) { err = "attn_post_conv: wrong shape"; return false; }
    w->taps_post = upload_f32_tensor(pack, *rtaps, stream, err);
    w->ffn_norm = upload_f32_tensor(pack, *pack.find("blk." + std::to_string(layer) + ".ffn_norm.weight"), stream, err);
    w->embd_norm = upload_f32_tensor(pack, *pack.find("token_embd_norm.weight"), stream, err);
    const TensorRef* rq = pack.find("blk." + std::to_string(layer) + ".ffn_res_query.weight");
    const TensorRef* tf = pack.find("blk." + std::to_string(layer) + ".ffn_post_conv.weight");
    if (!rq || rq->numel() != (uint64_t)E || !tf || tf->ne[0] != 4 || tf->ne[1] != (uint64_t)E) { err = "ffn_res_query/ffn_post_conv: wrong shape"; return false; }
    w->ffn_res_query = upload_f32_tensor(pack, *rq, stream, err);
    w->taps_ffn_post = upload_f32_tensor(pack, *tf, stream, err);
    return w->proj_out.data && w->taps_post && w->ffn_norm && w->embd_norm && w->ffn_res_query && w->taps_ffn_post;
}

void free_post_attn(PostAttnWeights* w) {
    free_quant_w(&w->proj_out); cudaFree(w->taps_post); cudaFree(w->ffn_norm); cudaFree(w->embd_norm);
    cudaFree(w->ffn_res_query); cudaFree(w->taps_ffn_post);
    std::memset(w, 0, sizeof(*w));
}

// widen the fp16 attention output to bf16 rows for the Gemm
// widen the fp16 attention output to f32 rows for the Q8_1 quantization
__global__ void f16_to_f32_rows(const uint16_t* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}


// the residual convolution + boundary residual (+ the MLP RMS norm of the single-state mix when mlp_input is
// given: one block over the row, the reduction is block-local; without it the row spreads over blocks - the
// layer chain's mix makes its own MLP input).
__global__ void post_attn_kernel(const float* __restrict__ o,        // [E] output projection row
                                  const float* __restrict__ taps,     // [E][4]
                                  const float* __restrict__ hid,      // [E] this visit's input state
                                  float* __restrict__ a_ring,         // [3][E] raw output rows
                                  const float* __restrict__ ffn_norm, // [E]
                                  float* __restrict__ resid,          // [E]
                                  float* __restrict__ mlp_input,      // [E]
                                  int boundary, int pos, const int* __restrict__ posp, int E, float eps) {
    if (posp) pos = *posp;                 // a captured graph passes the position through device memory
    float part = 0.f;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < E; c += (size_t)gridDim.x * blockDim.x) {
        const float x_now = o[c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = pos - k;
            const float x = (p == pos) ? x_now : (p >= 0 ? a_ring[(size_t)(p % 3) * E + c] : 0.f);
            acc = fmaf(taps[(size_t)c * 4 + (3 - k)], x, acc);
        }
        const float conv = (acc + x_now) * rsqrtf(5.0f);
        const float res = boundary ? conv : conv + hid[c];
        resid[c] = res;
        a_ring[(size_t)(pos % 3) * E + c] = x_now;
        part = fmaf(res, res, part);
    }
    if (!mlp_input || gridDim.x != 1) return;
    // single-state mix (n_blocks = 0): mixed = res
#pragma unroll
    for (int o8 = 16; o8 > 0; o8 >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o8);
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = red[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(red[0] / (float)E + eps);
    for (int c = threadIdx.x; c < E; c += blockDim.x) mlp_input[c] = resid[c] * inv * ffn_norm[c];
}

bool forward_embed_norm(const PostAttnWeights& w, const float* emb_row, float* x0_dev, void* stream) {
    // reuse the dense path's rms_norm_kernel through a tiny shim: upload, norm, keep on device
    // (the caller reads x0 back or feeds the dense visit)
    float* din = nullptr; uint16_t* dbf = nullptr;
    cudaMalloc(&din, w.n_embd * 4);
    cudaMalloc(&dbf, w.n_embd * 2);
    cudaMemcpyAsync(din, emb_row, w.n_embd * 4, cudaMemcpyHostToDevice, (cudaStream_t)stream);
    rms_norm_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(din, w.embd_norm, x0_dev, dbf, w.n_embd, w.rms_eps);
    cudaFree(din); cudaFree(dbf);
    return true;
}

// The fp16 attention row widened and quantized to Q8_1 in one kernel: native_quantize_q8_1's arithmetic
// (one thread per value, a warp per 32-value block: amax, d = q8_1_finite(amax/127), roundf(x/d) clamped, the
// fp16 sum of the widened values), so the output block is the one the separate widening + quantization wrote.
struct Q81Block { __half2 ds; int8_t qs[32]; };
__global__ void widen_quantize_q8_1(const uint16_t* __restrict__ in, Q81Block* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = __half2float(__ushort_as_half(in[i]));
    float am = fabsf(xi), sm = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o)); sm += __shfl_xor_sync(0xffffffffu, sm, o); }
    const float d = kernels::q8_1_finite(am / 127.0f);
    y[i / 32].qs[i % 32] = kernels::q8_1_quant(xi, d, am);
    if (i % 32 == 0) y[i / 32].ds = kernels::q8_1_ds(d, sm);
}

bool forward_post_attn(const PostAttnWeights& w, const uint16_t* attn_out_fp16,
                        const float* hid, int boundary, int pos, const int* posp,
                        float* resid, float* mlp_input, float* a_ring_dev,
                        void* q8_scratch, void* attn_f32_scratch, void* stream, std::string& err) {
    const int E = w.n_embd;
    (void)mlp_input;
    if (kernels::ink2_gemv_type_ok(w.proj_out.type)) {
        widen_quantize_q8_1<<<(3072 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(attn_out_fp16, (Q81Block*)q8_scratch, 3072);
        kernels::Ink2Mats mats;
        kernels::ink2_gemv_push(&mats, w.proj_out.type, w.proj_out.data, q8_scratch, resid /* the o row, reused below */, 3072,
                               w.proj_out.n_out);
        kernels::ink2_gemv_multi(mats, 3072, explicit_stream(stream));
    } else if (w.proj_out.type != 0) {
        widen_quantize_q8_1<<<(3072 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(attn_out_fp16, (Q81Block*)q8_scratch, 3072);
        kernels::native_mmvq(w.proj_out.type, w.proj_out.data, q8_scratch, resid /* the o row, reused below */, 3072,
                             w.proj_out.n_out, 1, explicit_stream(stream));
    } else {
        f16_to_f32_rows<<<(3072 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(attn_out_fp16, (float*)attn_f32_scratch, 3072);
        forward_lin(w.proj_out, (const float*)attn_f32_scratch, resid /* the o row, reused below */, q8_scratch, stream);
    }
    // the residual convolution + boundary residual; the MLP input norm comes with the chain's mix
    post_attn_kernel<<<mlp_input ? 1 : (E + 255) / 256, 256, 0, (cudaStream_t)stream>>>(resid, w.taps_post, hid, a_ring_dev, w.ffn_norm, resid, mlp_input, boundary, pos, posp, E, w.rms_eps);
    if (cudaGetLastError() != cudaSuccess) { err = "post_attn launch"; return false; }
    return true;
}

bool forward_dense_visit0(const DenseAttnWeights& w, const float* hid, int rows,
                          float* y_q, float* y_k, float* y_v, float* y_rel, float* y_gate, float* y_sink,
                          void* stream, std::string& err,
                          float* y_dyn_k, float* y_dyn_v, std::vector<float>* normed_out) {
    const int E = w.n_embd;
    if (rows > plan_cap) {
        if (plan_normed_f32) { cudaFree(plan_normed_f32); cudaFree(plan_normed_bf16); cudaFree(plan_hid_dev); cudaFree(plan_q8); }
        if (!ck(cudaMalloc(&plan_normed_f32, (size_t)3 * rows * E * 4), "normed f32", err)) return false;
        if (!ck(cudaMalloc(&plan_normed_bf16, (size_t)3 * rows * E * 2), "normed bf16", err)) return false;
        if (!ck(cudaMalloc(&plan_hid_dev, (size_t)rows * E * 4), "hid", err)) return false;
        if (!ck(cudaMalloc(&plan_q8, (size_t)3 * forward_q8_bytes(E, rows)), "q8", err)) return false;
        plan_cap = rows;
    }
    if (!ck(cudaMemcpyAsync(plan_hid_dev, hid, (size_t)rows * E * 4, cudaMemcpyHostToDevice, (cudaStream_t)stream), "hid up", err)) return false;
    const float* norms[3] = {w.norm_q, w.norm_k, w.norm_v};
    for (int j = 0; j < 3; ++j)
        rms_norm_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
            plan_hid_dev, norms[j], plan_normed_f32 + (size_t)j * rows * E,
            plan_normed_bf16 + (size_t)j * rows * E, E, w.rms_eps);
    if (normed_out) {
        normed_out->resize((size_t)3 * rows * E);
        cudaMemcpy(normed_out->data(), plan_normed_f32, normed_out->size() * 4, cudaMemcpyDeviceToHost);
    }
    return forward_dense_project(w, plan_normed_f32, plan_normed_f32 + (size_t)rows * E,
                                 plan_normed_f32 + (size_t)2 * rows * E, rows, y_q, y_k, y_v, y_rel,
                                 y_gate, y_sink, plan_q8, stream, err, y_dyn_k, y_dyn_v);
}

std::vector<uint16_t> rel_table_fp16(const Pack& pack, int layer) {
    const TensorRef* t = pack.find("blk." + std::to_string(layer) + ".attn_rel_bias.weight");
    const int rows = 16, extent = 1024;
    std::vector<float> f;
    std::string err;
    if (!t || t->ne[0] != (uint64_t)rows || t->ne[1] != (uint64_t)extent || !pack.dense_f32(*t, f, err)) return {};
    std::vector<uint16_t> out(f.size());
    for (int d = 0; d < extent; ++d)
        for (int i = 0; i < rows; ++i) {
            const __half h = __float2half(f[(size_t)d * rows + i]);
            std::memcpy(&out[(size_t)i * extent + d], &h, 2);
        }
    return out;
}

// ---- slice 5a/5b-2: the visit chain ----
namespace {

// The depth mix in two launches, both wide. MIX_SPLITS blocks a state make one pass over a slice of it
// (its sum of squares and its dots with the queries together, warp trees, one barrier) and leave their
// partials in the scratch; then one block a 256 columns reduces the partials (every block the same
// operations, so the same values), takes the softmax and writes its columns of the weighted rows, rereading
// the states. No fence, no cross-block handshake (the one-kernel form with a last-block epilogue paid two
// device fences a call; one block for all the rows read up to 147 KB through one CU).
struct MixStates { const float* p[8]; };
constexpr int MIX_MAXQ = 4, MIX_MAXS = 8, MIX_SPLITS = 4;

__device__ inline float warp_tree(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// scratch: part[MIX_SPLITS][MIX_MAXS], dot[MIX_SPLITS][MIX_MAXS][MIX_MAXQ]
__global__ void __launch_bounds__(256) mix_states_kernel(MixStates st, int n_states,
                                                         const float* __restrict__ queries, int n_q,
                                                         float* __restrict__ scratch, int E) {
    __shared__ float part8[8];
    __shared__ float dot8[8][MIX_MAXQ];
    const int i = blockIdx.y, w = threadIdx.x >> 5;
    const int slice = (E + MIX_SPLITS - 1) / MIX_SPLITS;
    const int c0 = blockIdx.x * slice, c1 = min(E, c0 + slice);
    const float* state = st.p[i];
    float part = 0.f;
    float dot[MIX_MAXQ] = {0.f, 0.f, 0.f, 0.f};
    for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        const float x = state[c];
        part = fmaf(x, x, part);
#pragma unroll
        for (int j = 0; j < MIX_MAXQ; ++j)
            if (j < n_q) dot[j] = fmaf(x, queries[(size_t)j * E + c], dot[j]);
    }
    part = warp_tree(part);
    if ((threadIdx.x & 31) == 0) part8[w] = part;
#pragma unroll
    for (int j = 0; j < MIX_MAXQ; ++j) {
        if (j >= n_q) break;
        const float d = warp_tree(dot[j]);
        if ((threadIdx.x & 31) == 0) dot8[w][j] = d;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float ms = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ms += part8[k];
        scratch[blockIdx.x * MIX_MAXS + i] = ms;
        float* pd = scratch + MIX_SPLITS * MIX_MAXS + (blockIdx.x * MIX_MAXS + i) * MIX_MAXQ;
        for (int j = 0; j < n_q; ++j) {
            float d = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) d += dot8[k][j];
            pd[j] = d;
        }
    }
}

__global__ void __launch_bounds__(256) mix_rows_kernel(MixStates st, int n_states, int n_q,
                                                       const float* __restrict__ scratch,
                                                       float* __restrict__ out, int E, float eps, float scale) {
    __shared__ float score[MIX_MAXQ][MIX_MAXS];
    __shared__ float prob[MIX_MAXQ][MIX_MAXS];
    __shared__ float inv_s[MIX_MAXS];
    const float* spart = scratch;
    const float* sdot = scratch + MIX_SPLITS * MIX_MAXS;
    if (threadIdx.x == 0) {
        for (int i = 0; i < n_states; ++i) {
            float ms = 0.f;
#pragma unroll
            for (int b = 0; b < MIX_SPLITS; ++b) ms += spart[b * MIX_MAXS + i];
            const float inv = 1.0f / sqrtf(ms / (float)E + eps);
            inv_s[i] = inv;
            for (int j = 0; j < n_q; ++j) {
                float d = 0.f;
#pragma unroll
                for (int b = 0; b < MIX_SPLITS; ++b) d += sdot[(b * MIX_MAXS + i) * MIX_MAXQ + j];
                score[j][i] = inv * d * scale;
            }
        }
    }
    __syncthreads();
    // the softmax, a warp a query: the maximum, the exponential elementwise, the sum in the states' order
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w < n_q) {
        float mx = -INFINITY;
        for (int q = 0; q < n_states; ++q) mx = fmaxf(mx, score[w][q]);
        const float e = (lane < n_states) ? expf(score[w][lane] - mx) : 0.f;
        float sum = 0.f;
        for (int q = 0; q < n_states; ++q) sum += __shfl_sync(0xffffffffu, e, q);
        if (lane < n_states) prob[w][lane] = e / sum;
    }
    __syncthreads();
    for (int j = 0; j < n_q; ++j)
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < E; c += gridDim.x * blockDim.x) {
            float acc = 0.f;
            for (int q = 0; q < n_states; ++q) acc = fmaf(prob[j][q], st.p[q][c] * inv_s[q], acc);
            out[(size_t)j * E + c] = acc;
        }
}

// the expert output's residual convolution over the visit's m ring, then the layer residual
__global__ void ffn_post_kernel(const float* __restrict__ moe, const float* __restrict__ taps,   // [E][4]
                                const float* __restrict__ ffn_inp, float* __restrict__ m_ring,  // [3][E]
                                float* __restrict__ out, int pos, const int* __restrict__ posp, int E) {
    if (posp) pos = *posp;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const float x_now = moe[c];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = pos - k;
        const float x = (p == pos) ? x_now : (p >= 0 ? m_ring[(size_t)(p % 3) * E + c] : 0.f);
        acc = fmaf(taps[(size_t)c * 4 + (3 - k)], x, acc);
    }
    out[c] = ffn_inp[c] + (acc + x_now) * rsqrtf(5.0f);
    m_ring[(size_t)(pos % 3) * E + c] = x_now;
}

// The chunked path's ffn_post: one block a (row, tile). The 4-tap conv reads the chunk's own expert
// rows for t >= k and the pre-chunk ring for the first rows - no ring writes inside the launch (rows
// t and t+3 would race on a slot); the caller refreshes the ring from the last three rows afterwards.
__global__ void ffn_post_rows_kernel(const float* __restrict__ moe_rows,      // [T][E]
                                     const float* __restrict__ taps,          // [E][4]
                                     const float* __restrict__ resid_rows,    // [T][E]
                                     const float* __restrict__ pre_ring,      // [3][E] (the ring at pos0-1..-3)
                                     float* __restrict__ out_rows,            // [T][E]
                                     float* __restrict__ m_ring,              // [3][E] (refreshed by the caller)
                                     int pos0, int T, int E) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const float x_now = moe_rows[(size_t)t * E + c];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = pos0 + t - k;
        const float x = (k == 0) ? x_now
                      : (p >= pos0) ? moe_rows[(size_t)(p - pos0) * E + c]
                      : (p >= 0) ? pre_ring[(size_t)(p % 3) * E + c] : 0.f;
        acc = fmaf(taps[(size_t)c * 4 + (3 - k)], x, acc);
    }
    out_rows[(size_t)t * E + c] = resid_rows[(size_t)t * E + c] + (acc + x_now) * rsqrtf(5.0f);
}

__global__ void softcap_kernel(float* __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}


constexpr int NFF = 1152;

}  // namespace

bool forward_dense_project(const DenseAttnWeights& w, const float* xq, const float* xk, const float* xv,
                           int rows, float* y_q, float* y_k, float* y_v, float* y_rel, float* y_gate, float* y_sink,
                           void* q8_scratch, void* stream, std::string& err,
                           float* y_dyn_k, float* y_dyn_v) {
    const int E = w.n_embd;
    const size_t qb = forward_q8_bytes(E, rows);
    uint8_t* q8 = (uint8_t*)q8_scratch;
    const bool shared = (xk == xq) && (xv == xq);
    // one Q8_1 quantization per distinct input (q; k and v when they differ from q); three contiguous rows
    // (the controller's three output streams) quantize as the columns of one call
    cudaStream_t st = explicit_stream(stream);
    const uint8_t* q8k = q8; const uint8_t* q8v = q8;
    if (!shared && rows == 1 && xk == xq + E && xv == xq + 2 * E) {
        kernels::native_quantize_q8_1(xq, q8, E, 3, st);
        q8k = q8 + qb; q8v = q8 + 2 * qb;
    } else {
    kernels::native_quantize_q8_1(xq, q8, E, rows, st);
    if (!shared) {
        if (xk != xq) { q8k = q8 + qb; kernels::native_quantize_q8_1(xk, (void*)q8k, E, rows, st); }
        if (xv != xq && xv != xk) { q8v = q8 + 2 * qb; kernels::native_quantize_q8_1(xv, (void*)q8v, E, rows, st); }
        else if (xv == xk) q8v = q8k;
    }
    }
    struct Out { const QuantW* w; const float* x; const uint8_t* xq8; float* y; };
    const Out outs[] = {
        {&w.proj_q, xq, q8, y_q}, {&w.proj_k, xk, q8k, y_k}, {&w.proj_v, xv, q8v, y_v},
        {&w.proj_rel, xq, q8, y_rel}, {&w.proj_gate, xq, q8, y_gate}, {&w.proj_sink, xq, q8, y_sink},
    };
    // the projections of one row in one launch (the grouped kernel takes the quantized types the Inkling
    // projections come in); what it does not take - the BF16 sink, several rows - keeps its own launch
    kernels::Ink2Mats mats;
    for (const auto& o : outs) {
        if (rows == 1 && kernels::ink2_gemv_push(&mats, o.w->type, o.w->data, o.xq8, o.y, E, o.w->n_out)) continue;
        if (o.w->type == 0) {
            for (int r = 0; r < rows; ++r) gemv_f32_kernel<<<o.w->n_out, 256, 0, (cudaStream_t)stream>>>(o.x + (size_t)r * E, (const float*)o.w->data, E, o.y + (size_t)r * o.w->n_out);
        } else kernels::native_mmvq(o.w->type, o.w->data, o.xq8, o.y, E, o.w->n_out, rows, st);
    }
    kernels::ink2_gemv_multi(mats, E, st);
    // the full layers' dynamic taps: the same normed K/V rows through the conv projections (f32 rows)
    if (y_dyn_k && y_dyn_v && w.proj_k_conv.data) {
        gemv_f32_kernel<<<32, 256, 0, (cudaStream_t)stream>>>(xk, (const float*)w.proj_k_conv.data, E, y_dyn_k);
        gemv_f32_kernel<<<32, 256, 0, (cudaStream_t)stream>>>(xv, (const float*)w.proj_v_conv.data, E, y_dyn_v);
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dense product launch"; return false; }
    return true;
}

void forward_norm_rows(const float* x_dev, int rows, const float* norm, float* out_f32, uint16_t* out_bf16,
                       int E, float eps, void* stream) {
    rms_norm_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(x_dev, norm, out_f32, out_bf16, E, eps);
}

size_t mix_scratch_bytes(int E) { return (size_t)MIX_SPLITS * MIX_MAXS * (1 + MIX_MAXQ) * 4; }

bool forward_mix(const float* const* states, int n_states, const float* queries, int n_q, float* out,
                 float* scratch, int E, float eps, void* stream) {
    if (n_states < 1 || n_states > 8 || n_q < 1 || n_q > 4) return false;
    MixStates st{};
    for (int i = 0; i < n_states; ++i) st.p[i] = states[i];
    mix_states_kernel<<<dim3(MIX_SPLITS, n_states), 256, 0, (cudaStream_t)stream>>>(st, n_states, queries, n_q, scratch, E);
    mix_rows_kernel<<<(unsigned)((E + 255) / 256), 256, 0, (cudaStream_t)stream>>>(st, n_states, n_q, scratch, out, E, eps,
                                                                     1.0f / sqrtf((float)E));
    return cudaGetLastError() == cudaSuccess;
}

// The chunked path's norms: one launch for all T tokens' rows (the decode form launches per token).
// One block per (token, row): the row's sum of squares (block reduce), then the weighted scale. The
// rows are strided - the mix's [T][4E] rows, the hid rows [T][E] (srow = 0 reads the same row for
// every norm), the qkv dst rows [3][T][E] - and the weight is picked per row.
__global__ void __launch_bounds__(256) norm_rows_chunk_kernel(const float* __restrict__ src,
                                                              size_t sstride, size_t srow,
                                                              float* __restrict__ dst,
                                                              size_t dstride, size_t drow,
                                                              const float* __restrict__ w0,
                                                              const float* __restrict__ w1,
                                                              const float* __restrict__ w2,
                                                              int E, float eps) {
    __shared__ float warp[8];
    const int row = blockIdx.x, t = blockIdx.y;
    const float* x = src + (size_t)t * sstride + (size_t)row * srow;
    float* out = dst + (size_t)row * drow + (size_t)t * dstride;
    const float* w = row == 0 ? w0 : row == 1 ? w1 : w2;
    float part = 0.f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) part = fmaf(x[c], x[c], part);
    part = warp_tree(part);
    if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += warp[k];
        warp[0] = 1.0f / sqrtf(sum / (float)E + eps);
    }
    __syncthreads();
    const float inv = warp[0];
    for (int c = threadIdx.x; c < E; c += blockDim.x) out[c] = x[c] * inv * w[c];
}

// The chunked post-attention: the fp16 attn_out rows widened to f32 (the projections' MMQ class),
// the o projection as one chunk MMQ, then the residual conv over all rows - the taps read the
// chunk's own rows for positions inside the chunk, the ring for the rows before pos0, and only the
// last three rows write the ring (what the next chunk's first rows read).
__global__ void __launch_bounds__(256) widen_f16_rows_kernel(const uint16_t* __restrict__ in,
                                                             float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < n) out[(size_t)t * n + i] = __half2float(__ushort_as_half(in[(size_t)t * n + i]));
}

__global__ void __launch_bounds__(256) post_attn_rows_kernel(const float* __restrict__ o_rows,
                                                             const float* __restrict__ taps,
                                                             const float* __restrict__ hid_rows,
                                                             float* __restrict__ resid_rows,
                                                             float* __restrict__ a_ring,
                                                             int E, int pos0, int T, int boundary) {
    const int t = blockIdx.y, pos = pos0 + t;
    const float* o = o_rows + (size_t)t * E;
    const float* hid = hid_rows + (size_t)t * E;
    float* resid = resid_rows + (size_t)t * E;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < E; c += gridDim.x * blockDim.x) {
        const float x_now = o[c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = pos - k;
            const float x = (k == 0) ? x_now
                          : (p >= pos0) ? o_rows[(size_t)(t - k) * E + c]
                                        : (p >= 0 ? a_ring[(size_t)(p % 3) * E + c] : 0.f);
            acc = fmaf(taps[(size_t)c * 4 + (3 - k)], x, acc);
        }
        const float conv = (acc + x_now) * rsqrtf(5.0f);
        resid[c] = boundary ? conv : conv + hid[c];
        if (t >= T - 3) a_ring[(size_t)(pos % 3) * E + c] = x_now;
    }
}

// The chunked router: one (expert, token) block per logit (the decode gemv's exact reduction order),
// then one block per token for the select.
__global__ void __launch_bounds__(256) gemv_f32_rows_kernel(const float* __restrict__ x_rows,
                                                            const float* __restrict__ w, int n_in,
                                                            float* __restrict__ y_rows, int n_out) {
    __shared__ float red[8];
    const int t = blockIdx.y;
    const float* x = x_rows + (size_t)t * n_in;
    const float* row = w + (size_t)blockIdx.x * n_in;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc = fmaf(x[i], row[i], acc);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += red[i];
        y_rows[(size_t)t * n_out + blockIdx.x] = sum;
    }
}

__global__ void router_select_rows_kernel(const float* __restrict__ logits_rows,
                                          const float* __restrict__ bias, int n_expert, int k,
                                          float scale, int32_t* __restrict__ ids_rows,
                                          float* __restrict__ weights_rows) {
    // one thread per token: the top-k by (sigmoid(logit) + bias, tie: lower id), then the softmax
    // weight - the select is trivial next to the gemv, and this keeps the ranking deterministic
    if (threadIdx.x != 0) return;
    const int t = blockIdx.x;
    const float* logits = logits_rows + (size_t)t * n_expert;
    int32_t* ids = ids_rows + (size_t)t * k;
    float* weights = weights_rows + (size_t)t * k;
    float sel[16];
    int rid[16];
    // the unfilled slots default to expert 0 with weight 0 (sel stays -INFINITY): a NaN logit must
    // not produce a -1 id - that id would walk the expert tables out of bounds downstream
    for (int r = 0; r < k; ++r) { sel[r] = -INFINITY; rid[r] = 0; }
    for (int j = 0; j < n_expert; ++j) {
        const float s = 1.0f / (1.0f + expf(-logits[j]));
        const float b = s + bias[j];
        if (sel[k - 1] >= b) continue;
        int r = k - 1;
        for (; r > 0 && (sel[r - 1] < b || (sel[r - 1] == b && rid[r - 1] > j)); --r) {
            sel[r] = sel[r - 1]; rid[r] = rid[r - 1];
        }
        sel[r] = s; rid[r] = j;
    }
    float sum = 0.f;
    for (int r = 0; r < k; ++r) sum += sel[r];
    const float denom = sum + 1e-20f;
    for (int r = 0; r < k; ++r) { ids[r] = rid[r]; weights[r] = sel[r] / denom * scale; }
}

void forward_norm_rows_chunk(const float* src, size_t sstride, size_t srow, float* dst,
                             size_t dstride, size_t drow, const float* const weights[3], int n_rows,
                             int T, int E, float eps, void* stream) {
    norm_rows_chunk_kernel<<<dim3(n_rows, T, 1), 256, 0, (cudaStream_t)stream>>>(
        src, sstride, srow, dst, dstride, drow, weights[0], weights[1], weights[2], E, eps);
}

// The chunked path's mix: a token dimension on both kernels (blockIdx.y/z). The states are the
// chunk's buf rows (slots[i], the hid slot last), the scratch is per token - parts [T][SPLITS][MAXS]
// and dots [T][SPLITS][MAXS][MAXQ] as two device pointers - and the rows land in the chunk's out
// rows ([T][4E]: n_q rows a token).
struct MixSlots { int s[8]; int n; int n_q; };

__global__ void __launch_bounds__(256) mix_states_chunk_kernel(const float* __restrict__ buf_base,
                                                               size_t slot_stride,
                                                               const float* __restrict__ hid_base,
                                                               const float* __restrict__ x_base,
                                                               MixSlots ms,
                                                               const float* __restrict__ queries,
                                                               float* __restrict__ parts,
                                                               float* __restrict__ dots, int E) {
    __shared__ float part8[8];
    __shared__ float dot8[8][MIX_MAXQ];
    const int i = blockIdx.y, t = blockIdx.z, w = threadIdx.x >> 5;
    const int slice = (E + MIX_SPLITS - 1) / MIX_SPLITS;
    const int c0 = blockIdx.x * slice, c1 = min(E, c0 + slice);
    const float* state = ms.s[i] == -1 ? hid_base + (size_t)t * E
                       : ms.s[i] == -2 ? x_base + (size_t)t * E
                                       : buf_base + (size_t)ms.s[i] * slot_stride + (size_t)t * E;
    float part = 0.f;
    float dot[MIX_MAXQ] = {0.f, 0.f, 0.f, 0.f};
    for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        const float x = state[c];
        part = fmaf(x, x, part);
#pragma unroll
        for (int j = 0; j < MIX_MAXQ; ++j)
            if (j < ms.n_q) dot[j] = fmaf(x, queries[(size_t)j * E + c], dot[j]);
    }
    part = warp_tree(part);
    if ((threadIdx.x & 31) == 0) part8[w] = part;
#pragma unroll
    for (int j = 0; j < MIX_MAXQ; ++j) {
        if (j >= ms.n_q) break;
        dot[j] = warp_tree(dot[j]);
        if ((threadIdx.x & 31) == 0) dot8[w][j] = dot[j];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += part8[k];
        parts[((size_t)t * MIX_SPLITS + blockIdx.x) * MIX_MAXS + i] = sum;
        float* pd = dots + ((size_t)t * MIX_SPLITS + blockIdx.x) * MIX_MAXS * MIX_MAXQ + (size_t)i * MIX_MAXQ;
        float dq[MIX_MAXQ] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int j = 0; j < MIX_MAXQ; ++j) dq[j] += dot8[k][j];
#pragma unroll
        for (int j = 0; j < MIX_MAXQ; ++j) pd[j] = dq[j];
    }
}

__global__ void __launch_bounds__(256) mix_rows_chunk_kernel(const float* __restrict__ buf_base,
                                                             size_t slot_stride,
                                                             const float* __restrict__ hid_base,
                                                             const float* __restrict__ x_base,
                                                             MixSlots ms,
                                                             const float* __restrict__ parts,
                                                             const float* __restrict__ dots,
                                                             float* __restrict__ out_rows, int E,
                                                             float eps, float scale) {
    const int t = blockIdx.y;
    __shared__ float score[MIX_MAXQ][MIX_MAXS];
    __shared__ float prob[MIX_MAXQ][MIX_MAXS];
    __shared__ float inv_s[MIX_MAXS];
    if (threadIdx.x == 0) {
        for (int i = 0; i < ms.n; ++i) {
            float sum = 0.f;
#pragma unroll
            for (int b = 0; b < MIX_SPLITS; ++b) sum += parts[((size_t)t * MIX_SPLITS + b) * MIX_MAXS + i];
            const float inv = 1.0f / sqrtf(sum / (float)E + eps);
            inv_s[i] = inv;
            for (int j = 0; j < ms.n_q; ++j) {
                float d = 0.f;
#pragma unroll
                for (int b = 0; b < MIX_SPLITS; ++b) d += dots[((size_t)t * MIX_SPLITS + b) * MIX_MAXS * MIX_MAXQ + (size_t)i * MIX_MAXQ + j];
                score[j][i] = inv * d * scale;
            }
        }
    }
    __syncthreads();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w < ms.n_q) {
        float mx = -INFINITY;
        for (int q = 0; q < ms.n; ++q) mx = fmaxf(mx, score[w][q]);
        const float e = (lane < ms.n) ? expf(score[w][lane] - mx) : 0.f;
        float sum = 0.f;
        for (int q = 0; q < ms.n; ++q) sum += __shfl_sync(0xffffffffu, e, q);
        if (lane < ms.n) prob[w][lane] = e / sum;
    }
    __syncthreads();
    for (int j = 0; j < ms.n_q; ++j)
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < E; c += gridDim.x * blockDim.x) {
            float acc = 0.f;
            for (int q = 0; q < ms.n; ++q) {
                const float* sp = ms.s[q] == -1 ? hid_base + (size_t)t * E
                                : ms.s[q] == -2 ? x_base + (size_t)t * E
                                                : buf_base + (size_t)ms.s[q] * slot_stride + (size_t)t * E;
                acc = fmaf(prob[j][q], sp[c] * inv_s[q], acc);
            }
            out_rows[(size_t)t * MIX_MAXQ * E + (size_t)j * E + c] = acc;
        }
}

bool forward_mix_chunk(const float* buf_base, size_t slot_stride, const float* hid_base,
                       const float* x_base, const int* slots, int n_states, const float* queries,
                       int n_q, float* scratch_rows, float* out_rows, int T, int E, void* stream) {
    if (n_states < 1 || n_states > 8 || n_q < 1 || n_q > 4) return false;
    MixSlots ms{};
    for (int i = 0; i < n_states; ++i) ms.s[i] = slots[i];
    ms.n = n_states;
    ms.n_q = n_q;
    cudaStream_t s = (cudaStream_t)stream;
    float* parts = scratch_rows;
    float* dots = scratch_rows + (size_t)T * MIX_SPLITS * MIX_MAXS;
    mix_states_chunk_kernel<<<dim3(MIX_SPLITS, n_states, T), 256, 0, s>>>(buf_base, slot_stride, hid_base, x_base, ms, queries, parts, dots, E);
    mix_rows_chunk_kernel<<<dim3((E + 255) / 256, T), 256, 0, s>>>(buf_base, slot_stride, hid_base, x_base, ms, parts, dots, out_rows, E, 1e-6f, 1.0f / sqrtf((float)E));
    return cudaGetLastError() == cudaSuccess;
}

void forward_ffn_post_rows(const float* moe_rows, const float* taps, const float* resid_rows,
                           const float* pre_ring, float* out_rows, float* m_ring, int pos0, int T, int E,
                           void* stream) {
    const dim3 grid((E + 255) / 256, (unsigned)T);
    ffn_post_rows_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(moe_rows, taps, resid_rows, pre_ring,
                                                                 out_rows, m_ring, pos0, T, E);
}

void forward_ffn_post(const PostAttnWeights& w, const float* moe, const float* ffn_inp, int pos, const int* posp,
                      float* m_ring_dev, float* out, void* stream) {
    ffn_post_kernel<<<(w.n_embd + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        moe, w.taps_ffn_post, ffn_inp, m_ring_dev, out, pos, posp, w.n_embd);
}

struct ChainScratch {
    float *y_q, *y_k, *y_v, *y_rel, *y_gate, *y_sink, *dyn_k, *dyn_v;
    float *qf, *sr, *sink_out;        // qf [24][128]: the clipped query row in float
    uint16_t *gate16, *attn_out;
    float* in[3];                  // normed q/k/v rows (f32)
    float *mix_out, *mix_scratch, *msgs;   // [4][E], [8][E], [4][E]
    float *resid, *mlp_in, *moe_out, *ctrl_scratch, *router_logits;
    int32_t* ids; float* weights;
    float *embd_row, *final_f32, *logits;
    uint8_t *q8_dense, *q8_attn, *q8_final;   // Q8_1 scratch: three input rows / the attention row / the final state
    float* attn_f32;                            // the attention output as f32 [3072]
    float* embd_pin = nullptr;      // the token's embedding row, dequantized on the host into pinned memory
    int* pos_pin = nullptr;         // the token's position for the device (pinned: a captured graph copies it)
    float* logits_pin = nullptr;    // the decode logits' pinned staging (the graph replay + a large
                                    // pageable D2H race on this ROCm)
    int* pos_dev = nullptr;
};

bool chain_alloc(ChainScratch*& c, int E, int vocab, std::string& err) {
    c = new ChainScratch();
    std::memset(c, 0, sizeof(ChainScratch));
    struct A { void** p; size_t bytes; const char* what; };
    const A allocs[] = {
        {(void**)&c->y_q, 3072 * 4, "y_q"}, {(void**)&c->y_k, 1024 * 4, "y_k"}, {(void**)&c->y_v, 1024 * 4, "y_v"},
        {(void**)&c->y_rel, 384 * 4, "y_rel"}, {(void**)&c->y_gate, 3072 * 4, "y_gate"}, {(void**)&c->y_sink, 24 * 4, "y_sink"},
        {(void**)&c->dyn_k, 32 * 4, "dyn_k"}, {(void**)&c->dyn_v, 32 * 4, "dyn_v"},
        {(void**)&c->qf, 24 * 128 * 4, "qf"}, {(void**)&c->sr, 24 * 16 * 4, "sr"},
        {(void**)&c->sink_out, 24 * 4, "sink_out"}, {(void**)&c->gate16, 24 * 128 * 2, "gate16"},
        {(void**)&c->attn_out, 24 * 128 * 2, "attn_out"},
        {(void**)&c->in[0], (size_t)3 * E * 4, "in"},
        {(void**)&c->mix_out, (size_t)4 * E * 4, "mix_out"}, {(void**)&c->mix_scratch, mix_scratch_bytes(E), "mix_scratch"},
        {(void**)&c->msgs, (size_t)4 * E * 4, "msgs"},
        {(void**)&c->resid, (size_t)E * 4, "resid"}, {(void**)&c->mlp_in, (size_t)E * 4, "mlp_in"},
        {(void**)&c->moe_out, (size_t)E * 4, "moe_out"},
        {(void**)&c->ctrl_scratch, ctrl_scratch_bytes(E), "ctrl_scratch"}, {(void**)&c->router_logits, 128 * 4, "router_logits"},
        {(void**)&c->ids, 8 * 4, "ids"}, {(void**)&c->weights, 8 * 4, "weights"},
        {(void**)&c->embd_row, (size_t)E * 4, "embd_row"}, {(void**)&c->final_f32, (size_t)E * 4, "final_f32"},
        {(void**)&c->logits, (size_t)vocab * 4, "logits"},
        {(void**)&c->q8_dense, 8 * forward_q8_bytes(E), "q8 dense"}, {(void**)&c->q8_attn, forward_q8_bytes(3072), "q8 attn"},
        {(void**)&c->q8_final, forward_q8_bytes(E), "q8 final"}, {(void**)&c->attn_f32, (size_t)3072 * 4, "attn f32"},
    };
    for (const auto& a : allocs) {
        if (!ck(cudaMalloc(a.p, a.bytes), a.what, err)) return false;
        if (a.p == (void**)&c->in[0]) { c->in[1] = c->in[0] + E; c->in[2] = c->in[0] + 2 * E; }
    }
    if (!ck(cudaMalloc(&c->pos_dev, 4), "pos", err)) return false;
    if (!ck(cudaHostAlloc(&c->embd_pin, (size_t)E * 4, cudaHostAllocDefault), "embedding row (pinned)", err)) return false;
    if (!ck(cudaHostAlloc(&c->pos_pin, 4, cudaHostAllocDefault), "position (pinned)", err)) return false;
    if (!ck(cudaHostAlloc(&c->logits_pin, (size_t)vocab * 4, cudaHostAllocDefault), "logits staging (pinned)", err)) return false;
    return true;
}

void chain_free(ChainScratch* c) {
    if (!c) return;
    cudaFree(c->y_q); cudaFree(c->y_k); cudaFree(c->y_v); cudaFree(c->y_rel); cudaFree(c->y_gate); cudaFree(c->y_sink);
    cudaFree(c->dyn_k); cudaFree(c->dyn_v); cudaFree(c->qf); cudaFree(c->sr); cudaFree(c->sink_out);
    cudaFree(c->gate16); cudaFree(c->attn_out); cudaFree(c->in[0]); cudaFree(c->mix_out);
    cudaFree(c->mix_scratch); cudaFree(c->msgs); cudaFree(c->resid); cudaFree(c->mlp_in);
    cudaFree(c->moe_out); cudaFree(c->ctrl_scratch); cudaFree(c->router_logits); cudaFree(c->ids); cudaFree(c->weights);
    cudaFree(c->embd_row); cudaFree(c->final_f32); cudaFree(c->logits);
    cudaFree(c->q8_dense); cudaFree(c->q8_attn); cudaFree(c->q8_final); cudaFree(c->attn_f32);
    cudaFree(c->pos_dev); cudaFreeHost(c->embd_pin); cudaFreeHost(c->pos_pin); cudaFreeHost(c->logits_pin);
    delete c;
}

// ---- the chunked prompt path (M-P1) ----
// The prompt runs visit-major over a chunk of T tokens: every stage runs for the whole chunk before the
// visit's next stage, the attention is the FA2 prefill kernel once a visit (the pages were written by the
// per-token PREP), and everything a later visit reads lives in chunk rows - 8 shadows for ForwardState's
// row buffers, T-row inputs/outputs for the visit's stages. Stages without a batch form yet keep their
// per-token kernels inside the stage loop - the same launches in the same order per token, so the same
// numerics; they are batched in the next slices (mix/controller over T, grouped experts, batched head).
struct ChunkScratch {
    float* buf[8] = {};                        // the row buffers' chunk shadows [T][E] (X0 = the embeddings)
    float *in_q, *in_k, *in_v;                 // [T][E] each: the visit's normed q/k/v rows
    float *mix_out, *msgs;                     // [T][4E] each
    float* mix_scratch_rows = nullptr;         // [T][SPLITS*(MAXS + MAXS*MAXQ)]
    float* ao32 = nullptr;                     // [T_pad][3072]: the attn_out rows widened to f32
    float* proj_rows = nullptr;                // [T][E]: the o projection rows
    float* router_rows = nullptr;              // [T][128]: the router logits rows
    float *y_q, *y_gate;                       // [T][3072]
    float *y_k, *y_v;                          // [T][1024]
    float* y_rel;                              // [T][384]
    float* y_sink;                             // [T][24]
    float* dyn_k;                              // [T][32] (+ the same for v, back to back)
    float *qf, *sr, *sink;                     // [T][24*128], [T][24*16], [T][24]
    uint16_t *attn_out;                        // [T][3072] fp16
    float* embd_rows_pin = nullptr;            // [T][E] pinned: the dequantized embedding rows' staging
    float* mlp_rows = nullptr;                 // [T][E]: the normed MLP inputs
    float* resid_rows = nullptr;               // [T][E]: the post-attention residuals
    float* moe_rows = nullptr;                 // [T][E]: the expert outputs
    int32_t* ids_rows = nullptr;               // [T][k]
    float* weights_rows = nullptr;             // [T][k]
    strata::inkling2::MoeChunkScratch* moesc = nullptr;
    float* ctrl_rank_rows = nullptr;           // [3][rank][T]
    float* ctrl_gf_rows = nullptr;             // [3][T][2E]
    float* ctrl_scalars = nullptr;             // [3][T][2]: the unit-RMS scalars (the ctrl sgemm path)
    float* ctrl_scratch_rows = nullptr;
    float* xf32 = nullptr;                     // [3][T_pad][E]: the normed inputs' f32 copies (the MMQ source)
    void* xq8 = nullptr;                       // the quantized rows for the chunk MMQ
    int32_t* bounds = nullptr;                 // [2] = {0, T} for the one-group Product
    int x16_rows = 0;                          // T padded to 128
    strata::prefill::mmq::Context mmq_ctx;
    strata::prefill::Gemm* gemm = nullptr;
    int t_cap = 0;                             // allocated T
    int t_rep = 0;                             // the T the pointer splits were last repointed to
    // the speculative-verify ring shadow (chunk_verify_shadow_*): per visit, the batch's raw
    // o-projection and expert rows - the rings' would-be content per position
    float* shadow_a = nullptr;                 // [48][T][E]
    float* shadow_m = nullptr;                 // [48][T][E]
    bool shadow_on = false;
    int shadow_T = 0;
};

bool chunk_alloc(ChunkScratch*& c, int E, int T, std::string& err) {
    c = new ChunkScratch();
    std::memset(c, 0, sizeof(*c));
    c->t_cap = T;
    c->t_rep = T;
    struct A { void** p; size_t bytes; const char* what; };
    const size_t TE = (size_t)T * E;
    const A allocs[] = {
        {(void**)&c->buf[0], 8 * TE * 4, "chunk buf shadows"},
        {(void**)&c->in_q, 3 * TE * 4, "chunk in qkv"},
        {(void**)&c->mix_out, (size_t)T * 4 * E * 4, "chunk mix_out"}, {(void**)&c->msgs, (size_t)T * 4 * E * 4, "chunk msgs"},
        {(void**)&c->mix_scratch_rows, (size_t)T * MIX_SPLITS * MIX_MAXS * (1 + MIX_MAXQ) * 4, "chunk mix scratch rows"},
        {(void**)&c->ao32, (size_t)T * 3072 * 4, "chunk ao32"}, {(void**)&c->proj_rows, TE * 4, "chunk proj rows"},
        {(void**)&c->router_rows, (size_t)T * 128 * 4, "chunk router rows"},
        {(void**)&c->y_q, (size_t)T * 3072 * 4, "chunk y_q"}, {(void**)&c->y_gate, (size_t)T * 3072 * 4, "chunk y_gate"},
        {(void**)&c->y_k, (size_t)T * 1024 * 4, "chunk y_k"}, {(void**)&c->y_v, (size_t)T * 1024 * 4, "chunk y_v"},
        {(void**)&c->y_rel, (size_t)T * 384 * 4, "chunk y_rel"}, {(void**)&c->y_sink, (size_t)T * 24 * 4, "chunk y_sink"},
        {(void**)&c->dyn_k, (size_t)T * 64 * 4, "chunk dyn"},
        {(void**)&c->qf, (size_t)T * 24 * 128 * 4, "chunk qf"}, {(void**)&c->sr, (size_t)T * 24 * 16 * 4, "chunk sr"},
        {(void**)&c->sink, (size_t)T * 24 * 4, "chunk sink"},
        {(void**)&c->attn_out, (size_t)T * 3072 * 2, "chunk attn_out"},
        {(void**)&c->mlp_rows, (size_t)T * E * 4, "chunk mlp"}, {(void**)&c->resid_rows, (size_t)T * E * 4, "chunk resid"},
        {(void**)&c->moe_rows, (size_t)T * E * 4, "chunk moe"},
        {(void**)&c->ids_rows, (size_t)T * 8 * 4, "chunk ids"}, {(void**)&c->weights_rows, (size_t)T * 8 * 4, "chunk weights"},
        {(void**)&c->ctrl_rank_rows, (size_t)3 * T * 64 * 4, "chunk ctrl rank"},
        {(void**)&c->ctrl_gf_rows, (size_t)3 * T * 2 * E * 4, "chunk ctrl gf"},
        {(void**)&c->ctrl_scalars, (size_t)3 * T * 2 * 4, "chunk ctrl scalars"},
        {(void**)&c->ctrl_scratch_rows, (size_t)3 * (2 * (size_t)E + 64) * 4, "chunk ctrl scratch"},
    };
    for (const auto& a : allocs)
        if (!ck(cudaMalloc(a.p, a.bytes), a.what, err)) return false;
    for (int i = 1; i < 8; ++i) c->buf[i] = c->buf[0] + (size_t)i * TE;   // AFTER the alloc (buf[0] is written by it)
    c->in_k = c->in_q + TE; c->in_v = c->in_q + 2 * TE;
    // the embedding rows' pinned staging (grows with the chunk; cudaFreeHost in chunk_free)
    if (!ck(cudaHostAlloc(&c->embd_rows_pin, TE * 4, cudaHostAllocDefault), "chunk embd rows (pinned)", err)) return false;
    return true;
}

void chain_reset(ChainScratch* c, void* stream) {
    if (!c) return;
    // the controller's message bank is the decode path's cross-token state: a fresh conversation
    // starts it zeroed (chain_alloc's cudaMalloc is zeroed memory, reset must restore exactly that)
    if (c->msgs) cudaMemsetAsync(c->msgs, 0, 4 * 2304 * 4, (cudaStream_t)stream);
}

void chunk_reset(ChunkScratch* c, int E, void* stream, bool skip_banks, bool skip_xq8) {
    if (!c) return;
    // the chunk shadows hold the depth-mix's state slots and the msg banks: the first chunk of the
    // next request reads the last request's banks unless they are zeroed.  Zero from the BASE
    // pointer with the allocation stride - forward_tokens repoints c->buf[i] to the per-call T
    // stride, and zeroing through those pointers with t_cap strides leaves most of the deep slots
    // un-zeroed (the next multi-chunk request then reads the previous request's state)
    const size_t TE = (size_t)c->t_cap * E;
    if (!skip_banks)
        for (int i = 0; i < 8; ++i)
            if (c->buf[0]) cudaMemsetAsync(c->buf[0] + (size_t)i * TE, 0, TE * 4, (cudaStream_t)stream);
    // the quantized activation buffers: the mmq tiles read past the last valid row, and rows beyond
    // this request's T hold earlier requests' data (the fresh-vs-after-big divergence) - a request
    // -start zero makes every call of the request see the same pad
    if (!skip_xq8 && c->xq8 && c->x16_rows)
        cudaMemsetAsync(c->xq8, 0, strata::prefill::mmq::q8_bytes(c->x16_rows, 3072), (cudaStream_t)stream);
}

void chunk_free(ChunkScratch* c) {
    if (!c) return;
    cudaFree(c->xf32); cudaFree(c->xq8); cudaFree(c->bounds);
    cudaFree(c->mlp_rows); cudaFree(c->resid_rows); cudaFree(c->moe_rows); cudaFree(c->ids_rows); cudaFree(c->weights_rows);
    cudaFree(c->ctrl_rank_rows); cudaFree(c->ctrl_gf_rows); cudaFree(c->ctrl_scalars); cudaFree(c->ctrl_scratch_rows);
    moe_chunk_free(c->moesc);
    // in_k/in_v are DERIVED pointers (in_q + TE, in_q + 2*TE): freeing them is a cudaFree on a
    // non-allocation address - a sticky "invalid argument" that poisons the next request's first
    // checked launch (the realloc path's visit-0 failures)
    cudaFree(c->shadow_a); cudaFree(c->shadow_m);
    cudaFree(c->buf[0]); cudaFree(c->in_q);
    cudaFree(c->mix_out); cudaFree(c->msgs); cudaFree(c->mix_scratch_rows);
    cudaFree(c->ao32); cudaFree(c->proj_rows); cudaFree(c->router_rows);
    cudaFree(c->y_q); cudaFree(c->y_gate); cudaFree(c->y_k); cudaFree(c->y_v); cudaFree(c->y_rel); cudaFree(c->y_sink);
    cudaFree(c->dyn_k); cudaFree(c->qf); cudaFree(c->sr); cudaFree(c->sink);
    cudaFree(c->attn_out);
    cudaFreeHost(c->embd_rows_pin);
    delete c;
}

bool chunk_warmup(ForwardState& st, int E, int T, std::string& err) {
    if (st.chunk && st.chunk->t_cap >= T) return true;
    chunk_free(st.chunk);
    return chunk_alloc(st.chunk, E, T, err);
}

namespace {
bool g_shadow_armed = false;   // the walk arms before the verify's forward_tokens; the chunk
                               // (and the shadow buffers) may not exist until the forward runs
}

void chunk_verify_shadow_arm(ForwardState& st) {
    (void) st;
    g_shadow_armed = true;
}

void chunk_verify_shadow_restore(ForwardState& st, int pos0, int n_confirmed) {
    if (!st.chunk) return;
    ChunkScratch& ch = *st.chunk;
    ch.shadow_on = false;
    g_shadow_armed = false;
    if (!ch.shadow_a || n_confirmed <= 0) return;
    const int E = st.n_embd;
    const int n = std::min(n_confirmed, ch.shadow_T);
    cudaStream_t s = explicit_stream(nullptr);
    // rewrite each visit's ring slots with the confirmed rows, newest first (the slot of
    // position p holds p % 3's row; the last write must be the newest confirmed position)
    for (int j = 0; j < 3 && j < n; ++j) {
        const int t = n - 1 - j;
        const int p = pos0 + t;
        if (p < 0) continue;
        const size_t off = (size_t) (p % 3) * E;
        for (int v = 0; v < 48; ++v) {
            cudaMemcpyAsync(st.a_rings + (size_t) v * 3 * E + off, ch.shadow_a + ((size_t) v * ch.shadow_T + t) * E,
                            E * 4, cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(st.m_rings + (size_t) v * 3 * E + off, ch.shadow_m + ((size_t) v * ch.shadow_T + t) * E,
                            E * 4, cudaMemcpyDeviceToDevice, s);
        }
    }
    cudaStreamSynchronize(s);
}


bool forward_tokens(const Inkling2Model& m, ForwardState& st, const int* tokens, int T, float* logits_out,
                    void* stream_, std::string& err, float* logits_all, const ForwardHooks* hooks) {
    const Geometry& g = m.pack().geo();
    static const bool dbg = INKLING2MINI_GETENV("STRATA_INKLING2MINI_CHUNK_DEBUG", "STRATA_INKLING_CHUNK_DEBUG") != nullptr;
    // STRATA_INKLING_VISIT_DUMP=<file>: per visit, rows t=0 and t=T-1 of hid_buf/attn_out/mlp_rows/
    // out_buf with a (pos0,T,v) header - the multi-chunk bisect against a single-chunk run over the
    // same positions (the state-carry hunt)
    static FILE* vdumpf = [] { const char* p_ = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VISIT_DUMP", "STRATA_INKLING_VISIT_DUMP"); return p_ ? std::fopen(p_, "wb") : nullptr; }();
    static FILE* pdumpf = [] { const char* p_ = INKLING2MINI_GETENV("STRATA_INKLING2MINI_PAGE_DUMP", "STRATA_INKLING_PAGE_DUMP"); return p_ ? std::fopen(p_, "wb") : nullptr; }();
    static std::vector<float> vrow_f;
    static std::vector<uint16_t> vrow_h;
    const int E = g.n_embd;
    cudaStream_t s = stream_ ? (cudaStream_t)stream_ : explicit_stream(nullptr);
    auto t_last = std::chrono::steady_clock::now();
    const auto mark = [&](const char* what, int v_) {
        if (!dbg) return;
        if (!ck(cudaStreamSynchronize(s), ("chunk sync after " + std::string(what)).c_str(), err)) {
            std::fprintf(stderr, "  [chunk] FAULT AFTER %s (v%d)\n", what, v_);
            std::exit(3);
        }
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "  [chunk] %s (v%d) %.3f ms\n", what, v_,
                     std::chrono::duration<double, std::milli>(now - t_last).count());
        t_last = now;
    };
    ChainScratch& c = *st.chain;
    if (!st.chunk || st.chunk->t_cap < T) {
        // cudaFree does not order against a non-blocking stream: drain first or the free races
        // the prompt's pending kernels (the allocator's bookkeeping then hands out bad memory)
        if (!ck(cudaStreamSynchronize(s), "chunk realloc sync", err)) return false;
        chunk_free(st.chunk);
        if (!chunk_alloc(st.chunk, E, T, err)) return false;
    }
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_LAUNCH_DEBUG", "STRATA_INKLING_LAUNCH_DEBUG")) { const cudaError_t _e = cudaGetLastError(); std::fprintf(stderr, "inkling2 serve: post-realloc sticky: %s\n", cudaGetErrorString(_e)); }
    ChunkScratch& ch = *st.chunk;
    if (g_shadow_armed) {
        // the chunk is allocated above; now the shadow buffers (they follow t_cap)
        if (!ch.shadow_a) {
            const size_t bytes = (size_t) 48 * ch.t_cap * E * 4;
            if (!ck(cudaMalloc(&ch.shadow_a, bytes), "verify shadow a", err) ||
                !ck(cudaMalloc(&ch.shadow_m, bytes), "verify shadow m", err)) return false;
        }
        ch.shadow_on = true;
        ch.shadow_T = T;
    }
    static const bool no_repoint = INKLING2MINI_GETENV("STRATA_INKLING2MINI_SERVE_NO_REPOINT", "STRATA_SERVE_NO_REPOINT") != nullptr;
    {   // a reused context (t_cap > T) keeps the allocation strides; the launches below are all
        // T-strided, so repoint the slot/group splits or the k/v norms and the buf slots read
        // from the wrong offsets (the multi-chunk prefill corruption, visit-0 FA2 entry)
        const size_t TEc = (size_t)ch.t_cap * E;
        const size_t TE = (size_t)T * E;
        // repoint when the CALL's T differs from the LAST-REPOINTED T - not from t_cap: after
        // warmup(1024), a 32-token and a 33-token request both repoint (to 32E, then 33E); the
        // next 1024-token chunk matches t_cap but the pointers still sit at the 33E stride
        // (the serve's slot-overflow fault)
        if (ch.t_rep != T && !no_repoint) {
            for (int i = 1; i < 8; ++i) ch.buf[i] = ch.buf[0] + (size_t)i * TE;
            ch.in_k = ch.in_q + TE;
            ch.in_v = ch.in_q + 2 * TE;
            ch.t_rep = T;
        }
    }
    Session& sess = st.sess;
    static thread_local std::vector<VisitStep> plan;
    static thread_local const Geometry* plan_geo = nullptr;
    if (plan_geo != &g) { plan = walk_plan(g); plan_geo = &g; }
    const int pos0 = st.pos;
    const bool tap = hooks && hooks->set();
    if (tap && hooks->begin) hooks->begin(hooks->ctx, T, pos0, s);
    const int k_used = g.n_used;
    if (!ch.moesc || moe_chunk_cap(ch.moesc) < T) {   // grows with the first bigger T, not just the first call
        if (ch.moesc) moe_chunk_free(ch.moesc);
        ch.moesc = moe_chunk_create(T, k_used, E, 128, err);
        if (!ch.moesc) { err = "chunk moesc: " + err; return false; }
    }
    // 0) the embeddings (dequantized on the host, one row a token) and their norm: the rows land in
    // the chunk's pinned staging (each row private — no sync in the loop), ONE H2D carries the
    // chunk, and the norm is one launch over the T rows (rms_norm_kernel's grid grown to T; the
    // per-row math is unchanged, row = blockIdx.x = the token)
    {
        const PostAttnWeights& w0 = m.layer(0).post;
        for (int t = 0; t < T; ++t)
            if (!m.pack().embedding_row_f32(tokens[t], ch.embd_rows_pin + (size_t)t * E, err)) return false;
        if (!ck(cudaMemcpyAsync(ch.buf[ForwardState::X0], ch.embd_rows_pin, (size_t)T * E * 4, cudaMemcpyHostToDevice, s), "chunk embd rows", err)) return false;
        rms_norm_kernel<<<T, 256, 0, s>>>(ch.buf[ForwardState::X0], w0.embd_norm, ch.buf[ForwardState::X0], nullptr, E, w0.rms_eps);
    }
    // 1) the 48 visits, visit-major
    for (const VisitStep& step : plan) {
        const int v = step.visit, l = step.layer;
        const LayerWeights& lw = m.layer(l);
        const DenseAttnWeights& aw = lw.attn;
        const PostAttnWeights& pw = lw.post;
        const bool full = lw.full;
        const bool boundary = (l % 6 == 0);
        float* const hid_buf = step.hid_buf == ForwardState::X0 ? ch.buf[ForwardState::X0] : ch.buf[step.hid_buf];
        float* const out_buf = ch.buf[step.out_buf];
        // ---- the attention's inputs, batched: both mixes over the chunk's rows in two launches (the
        // states are the buf rows, the hid row comes in separately), the norms write the chunk rows
        // directly - no decode buffers, no per-token D2D copies. ----
        {
            const float* norms[3] = {aw.norm_q, aw.norm_k, aw.norm_v};
            if (aw.n_res_q == 0) {
                const float* wq[3] = {aw.norm_q, aw.norm_q, aw.norm_q};
                forward_norm_rows_chunk(hid_buf, E, 0, ch.in_q, E, (size_t)T * E, wq, 3, T, E, aw.rms_eps, s);
            } else {
                int slots[8];
                for (int i = 0; i < step.n_blocks; ++i) slots[i] = step.blocks[i];
                slots[step.n_blocks] = -1;
                if (!forward_mix_chunk(ch.buf[0], (size_t)T * E, hid_buf, nullptr, slots, step.n_blocks + 1, aw.res_query, aw.n_res_q, ch.mix_scratch_rows, ch.mix_out, T, E, s)) { err = "chunk mix"; return false; }
                if (!step.msgs) {
                    if (full) {
                        forward_norm_rows_chunk(ch.mix_out, (size_t)4 * E, E, ch.in_q, E, (size_t)T * E, norms, 3, T, E, aw.rms_eps, s);
                    } else {
                        const float* wq[3] = {aw.norm_q, aw.norm_q, aw.norm_q};
                        forward_norm_rows_chunk(ch.mix_out, (size_t)4 * E, 0, ch.in_q, E, (size_t)T * E, wq, 3, T, E, aw.rms_eps, s);
                    }
                } else {
                    const int bslots[2] = {step.bank[0], step.bank[1]};
                    if (!forward_mix_chunk(ch.buf[0], (size_t)T * E, nullptr, nullptr, bslots, 2, m.msg_query(l, 0), 4, ch.mix_scratch_rows, ch.msgs, T, E, s)) { err = "chunk msg mix"; return false; }
                    const int ctrl_idx[3] = {0, 1, 2};
                    if (!ctrl_run_chunk(lw.ctrl, ctrl_idx, 3, ch.mix_out, 4 * E, full ? E : 0, ch.msgs, 4 * E, norms, ch.in_q, ch.in_k, ch.in_v, T, ch.ctrl_rank_rows, ch.ctrl_gf_rows, ch.ctrl_scalars, s, err)) return false;
                }
            }
        }
        { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("visit ") + std::to_string(v) + " chunk inputs (mix/norm): " + cudaGetErrorString(_e)
            + (INKLING2MINI_GETENV("STRATA_INKLING2MINI_LAUNCH_DEBUG", "STRATA_INKLING_LAUNCH_DEBUG") ? (std::string(" [hid=") + std::to_string((size_t)hid_buf) + " inq=" + std::to_string((size_t)ch.in_q) + " T=" + std::to_string(T) + " t_cap=" + std::to_string(ch.t_cap) + " t_rep=" + std::to_string(ch.t_rep) + "]") : std::string()); return false; } }
        mark("inputs", v);
        // ---- the projections for the whole chunk, in the DECODE numerics class: the rows quantized to
        // Q8_1 once (mmq::quantize, f32 source) and one grouped-MMQ launch per projection (mmq::Product
        // n = 1). The f32 projections (sink) keep their per-row gemv; the full layers' dynamic taps run
        // per row. (Gemm::native's f16 activations are a different class: measured KL 0.11 against the
        // reference after 48 visits, against <= 0.008 for this form.)
        {
            if (!ch.xf32 || ch.x16_rows < T) {
                if (ch.xf32) { if (!ck(cudaStreamSynchronize(s), "xf32 realloc sync", err)) return false; cudaFree(ch.xf32); }
                ch.x16_rows = ((T + 127) / 128) * 128;
                if (!ck(cudaMalloc(&ch.xf32, (size_t)3 * ch.x16_rows * E * 4), "chunk xf32", err)) return false;
            }
            for (int j = 0; j < 3; ++j)
                if (!ck(cudaMemcpyAsync(ch.xf32 + (size_t)j * ch.x16_rows * E,
                                   (j == 0 ? ch.in_q : j == 1 ? ch.in_k : ch.in_v), (size_t)T * E * 4, cudaMemcpyDeviceToDevice, s), "xf32", err)) return false;
            if (!ch.xq8 || ch.x16_rows < T) {
                if (ch.xq8) { if (!ck(cudaStreamSynchronize(s), "xq8 realloc sync", err)) return false; cudaFree(ch.xq8); }
                if (!ck(cudaMalloc(&ch.xq8, strata::prefill::mmq::q8_bytes(ch.x16_rows, 3072)), "chunk xq8", err)) return false;
            }
            if (!ch.bounds) { if (!ck(cudaMalloc(&ch.bounds, 8), "chunk bounds", err)) return false; }
            const int32_t bounds_h[2] = {0, T};
            // a synchronous copy: bounds_h is a stack array, and an async copy still pending when
            // the visit's frame is gone reads reused stack - the products then run on garbage bounds
            if (!ck(cudaMemcpy(ch.bounds, bounds_h, 8, cudaMemcpyHostToDevice), "chunk bounds", err)) return false;
            strata::prefill::mmq::Context& ctx = ch.mmq_ctx;
            struct O { const QuantW* w; const float* x; float* y; int n_out; };
            const O outs[] = {
                {&aw.proj_q, ch.xf32, ch.y_q, 3072}, {&aw.proj_k, ch.xf32 + (size_t)ch.x16_rows * E, ch.y_k, 1024},
                {&aw.proj_v, ch.xf32 + 2 * (size_t)ch.x16_rows * E, ch.y_v, 1024}, {&aw.proj_rel, ch.xf32, ch.y_rel, 384},
                {&aw.proj_gate, ch.xf32, ch.y_gate, 3072}, {&aw.proj_sink, ch.xf32, ch.y_sink, 24},
            };
            for (const auto& o : outs) {
                if (o.w->type == 0) {
                    // the f32 projection batched over the chunk's rows (gemv_f32_rows: the same
                    // per-row dot, warp reduction and block sum as gemv_f32_kernel — replaces the
                    // per-token launch loop, one launch per projection per visit)
                    gemv_f32_rows_kernel<<<dim3(o.n_out, T), 256, 0, s>>>(o.x, (const float*)o.w->data, E, o.y, o.n_out);
                } else if (strata::prefill::mmq::supported(o.w->type) && strata::prefill::mmq::fits(o.w->type, o.n_out)) {
                    strata::prefill::mmq::quantize(o.x, nullptr, ch.xq8, o.w->type, E, E, T, s);
                    strata::prefill::mmq::Product p;
                    p.w = o.w->data; p.type = o.w->type; p.w_rows = o.n_out; p.w_cols = E; p.expert_bytes = 0;
                    p.n = 1; p.xq = ch.xq8; p.bounds = ch.bounds; p.ids = nullptr;
                    p.total_rows = T; p.max_rows = T; p.dst = o.y; p.ld_dst = o.n_out;
                    ctx.run(p, s);
                } else {
                    // the multi-column mmvq packs at most 8 activation columns: 8 tokens per launch
                    // STRATA_MMVQ_TOKEN_COLS8=0: the per-token launches (the bits A/B for the
                    // multi-column exactness; the column batching is off if bits differ)
                    static const int cols8 = [] {
                        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MMVQ_TOKEN_COLS8", "STRATA_MMVQ_TOKEN_COLS8");
                        return !e || e[0] != '0';
                    }();
                    for (int t8 = 0; t8 < T; t8 += (cols8 ? 8 : 1)) {
                        const int n = std::min(cols8 ? 8 : 1, T - t8);
                        strata::kernels::native_quantize_q8_1(o.x + (size_t)t8 * E, c.q8_dense, E, n, s);
                        strata::kernels::native_mmvq(o.w->type, o.w->data, c.q8_dense, o.y + (size_t)t8 * o.n_out, E, o.n_out, n, s);
                    }
                }
            }
            if (full && aw.taps_k && aw.proj_k_conv.data) {
                // the dyn taps batched over the chunk's rows (gemv_f32_rows: the same per-row
                // dot and reduction as gemv_f32_kernel, one launch per projection per visit)
                gemv_f32_rows_kernel<<<dim3(32, T), 256, 0, s>>>(ch.in_k, (const float*)aw.proj_k_conv.data, E, ch.dyn_k, 32);
                gemv_f32_rows_kernel<<<dim3(32, T), 256, 0, s>>>(ch.in_v, (const float*)aw.proj_v_conv.data, E, ch.dyn_k + (size_t)ch.t_cap * 32, 32);
            }
            { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("visit ") + std::to_string(v) + " chunk dense: " + cudaGetErrorString(_e); return false; } }
        }
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_LAUNCH_DEBUG", "STRATA_INKLING_LAUNCH_DEBUG")) { const cudaError_t _e = cudaGetLastError(); std::fprintf(stderr, "inkling2 serve: pre-visit0 sticky: %s\n", cudaGetErrorString(_e)); }
        mark("proj", v);
        // ---- PREP for the chunk's rows in ONE launch: the conv taps of the chunk's own rows read
        // the y_k/y_v bases (the ring keeps only the pre-chunk state; each row still writes its raw
        // copy and its page), so no per-token ring race and no T launches per visit ----
        // the batched rows prep is the default (bit-identical to the per-token form on every
        // canonical reference: IQ3_XXS a09e1721@2K / 80e03d89@8K, Q2_K_XL ac74ebd6@2K / 58a370a7@8K;
        // the four-cell table in prefill-port-notes.md).  STRATA_INKLING_ATTN_PREP_ROWS=0 opts out
        // (the per-token loop).  POSTMORTEM for the next person batching a ring-structured kernel:
        // the first two attempts failed parity because the batch WROTE what early rows READ — the
        // rules are (1) SNAPSHOT what early rows read (the ring slots < the batch's first row) and
        // hand it to the kernel, (2) give every ring slot ONE writer per launch (ring_from floor).
        static float* tail = nullptr;   // the pre-chunk ring-tail snapshot (24 KiB: k rows | v rows)
        if (![&] { const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_ATTN_PREP_ROWS", "STRATA_INKLING_ATTN_PREP_ROWS");
                  return e && e[0] == '0'; }()) {
        // the chunk head: 3 per-token preps own the ring transition (their taps read the ring
        // sequentially, stream-ordered); the batch that follows never reads the ring at all -
        // its taps read the y bases in-chunk, so its ring writes race nothing
        for (int t = 0; t < 4 && t < T; ++t) {
            strata::kernels::inkling2_attn_prep_pos(ch.y_q + (size_t)t * 3072, ch.y_k + (size_t)t * 1024,
                                                    ch.y_v + (size_t)t * 1024, ch.y_rel + (size_t)t * 384,
                                                    ch.y_sink + (size_t)t * 24, aw.taps_k, aw.taps_v,
                                                    full ? ch.dyn_k + (size_t)t * 32 : nullptr,
                                                    full ? ch.dyn_k + (size_t)ch.t_cap * 32 + (size_t)t * 32 : nullptr,
                                                    aw.q_clip, aw.rel_clip, sess.visit_conv_ring_k(v), sess.visit_conv_ring_v(v),
                                                    sess.writable_table(v), pos0 + t, !full,
                                                    ch.qf + (size_t)t * 3072, ch.sr + (size_t)t * 384, ch.sink + (size_t)t * 24,
                                                    g.qk_clip, g.rel_clip, g.log_alpha, g.log_floor, nullptr, s);
        }
        {   // the private tail: the ring slots the batch's first rows tap (chunk rows 3, 2, 1 ->
            // tail[0..2]), snapshotted AFTER the head preps wrote them and BEFORE the batch, so the
            // batch's writes (ring_from=0) race nothing (24 KiB, one-time alloc)
            if (!tail) ck(cudaMalloc(&tail, 3 * 1024 * 2 * 4), "prep rows tail", err);
            for (int j = 0; j < 3; ++j) {
                const size_t slot = (size_t)((pos0 + 3 - j) % 3 + 3) % 3;
                ck(cudaMemcpyAsync(tail + (size_t)j * 1024, sess.visit_conv_ring_k(v) + slot * 1024, 4096, cudaMemcpyDeviceToDevice, s), "tail k", err);
                ck(cudaMemcpyAsync(tail + 3 * 1024 + (size_t)j * 1024, sess.visit_conv_ring_v(v) + slot * 1024, 4096, cudaMemcpyDeviceToDevice, s), "tail v", err);
            }
        }
        // the batch starts at chunk row 4: its first rows' pre-chunk-side taps (<= 3 back, landing on
        // chunk rows 1..3) read the snapshot above; deeper taps read the y bases; the batch never
        // reads the ring, so its own ring writes race nothing
        if (T > 4)
            strata::kernels::inkling2_attn_prep_rows(ch.y_q + 4 * 3072, ch.y_k + 4 * 1024, ch.y_v + 4 * 1024,
                                                     ch.y_rel + 4 * 384, ch.y_sink + 4 * 24, aw.taps_k, aw.taps_v,
                                                     full ? ch.dyn_k + 4 * 32 : nullptr,
                                                     full ? ch.dyn_k + ((size_t)ch.t_cap + 4) * 32 : nullptr,
                                                     aw.q_clip, aw.rel_clip, sess.visit_conv_ring_k(v), sess.visit_conv_ring_v(v),
                                                     sess.writable_table(v), pos0 + 4, T - 4, !full,
                                                     ch.qf + 4 * 3072, ch.sr + 4 * 384, ch.sink + 4 * 24,
                                                     g.qk_clip, g.rel_clip, g.log_alpha, g.log_floor, tail, tail + 3 * 1024, s);
        } else {
        for (int t = 0; t < T; ++t) {
            strata::kernels::inkling2_attn_prep_pos(ch.y_q + (size_t)t * 3072, ch.y_k + (size_t)t * 1024,
                                                    ch.y_v + (size_t)t * 1024, ch.y_rel + (size_t)t * 384,
                                                    ch.y_sink + (size_t)t * 24, aw.taps_k, aw.taps_v,
                                                    full ? ch.dyn_k + (size_t)t * 32 : nullptr,
                                                    full ? ch.dyn_k + (size_t)ch.t_cap * 32 + (size_t)t * 32 : nullptr,
                                                    aw.q_clip, aw.rel_clip, sess.visit_conv_ring_k(v), sess.visit_conv_ring_v(v),
                                                    sess.writable_table(v), pos0 + t, !full,
                                                    ch.qf + (size_t)t * 3072, ch.sr + (size_t)t * 384, ch.sink + (size_t)t * 24,
                                                    g.qk_clip, g.rel_clip, g.log_alpha, g.log_floor, nullptr, s);
        }
        }
        { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("visit ") + std::to_string(v) + " chunk prep: " + cudaGetErrorString(_e); return false; } }
        if (const char* df = INKLING2MINI_GETENV("STRATA_INKLING2MINI_PREP_DUMP", "STRATA_PREP_DUMP")) {   // the differential instrument: the prep's own outputs
            static bool dumped = false;
            if (!dumped && v == 0) {
                dumped = true;
                std::vector<float> qf((size_t)T * 3072), sr((size_t)T * 384), sink((size_t)T * 24);
                ck(cudaMemcpyAsync(qf.data(), ch.qf, qf.size() * 4, cudaMemcpyDeviceToHost, s), "dump qf", err);
                ck(cudaMemcpyAsync(sr.data(), ch.sr, sr.size() * 4, cudaMemcpyDeviceToHost, s), "dump sr", err);
                ck(cudaStreamSynchronize(s), "dump sync", err);
                FILE* f = std::fopen((std::string(df) + ".qf").c_str(), "wb");
                std::fwrite(qf.data(), 4, qf.size(), f); std::fclose(f);
                f = std::fopen((std::string(df) + ".sr").c_str(), "wb");
                std::fwrite(sr.data(), 4, sr.size(), f); std::fclose(f);
                std::fprintf(stderr, "  [prep-dump] v0 T %d: qf/sr written to %s.{qf,sr}\n", T, df);
            }
        }
        mark("prep", v);
        // ---- the attention: the DPP8 flash form over the chunk (the rel bias folded in-kernel
        //      from the fp16 [16][1024] table; the gate read as f32 straight from y_gate) ----
        // STRATA_INKLING_FA2_SUB=1: an event span around the launch (a diagnostic)
        static const bool fa2sub = INKLING2MINI_GETENV("STRATA_INKLING2MINI_FA2_SUB", "STRATA_INKLING_FA2_SUB") != nullptr;
        static cudaEvent_t fev[2] = {};
        if (fa2sub && !fev[0]) for (auto& e : fev) cudaEventCreate(&e);
        if (fa2sub) cudaEventRecord(fev[0], s);
        strata::kernels::inkling2_prefill_attn_flash(ch.qf, ch.sr, m.rel_table(l), ch.sink, ch.y_gate,
                                                     sess.writable_table(v), ch.attn_out, pos0, T, !full, s);
        if (fa2sub) {
            cudaEventRecord(fev[1], s);
            cudaEventSynchronize(fev[1]);
            float at = 0;
            cudaEventElapsedTime(&at, fev[0], fev[1]);
            std::fprintf(stderr, "[fa2sub] flash %.3f\n", at);
        }
        { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("visit ") + std::to_string(v) + " chunk fa2: " + cudaGetErrorString(_e); return false; } }
        mark("fa2", v);
        // ---- post-attention, ffn mix/norm/controller, router: batched over the chunk's rows (the
        // per-token loop stays as the fallback for projections the chunk MMQ cannot take) ----
        const bool proj_mmq = strata::prefill::mmq::supported(pw.proj_out.type) && strata::prefill::mmq::fits(pw.proj_out.type, E);
        if (proj_mmq) {
            widen_f16_rows_kernel<<<dim3((3072 + 255) / 256, T), 256, 0, s>>>(ch.attn_out, ch.ao32, 3072);
            strata::prefill::mmq::quantize(ch.ao32, nullptr, ch.xq8, pw.proj_out.type, 3072, 3072, T, s);
            {
                strata::prefill::mmq::Product p;
                p.w = pw.proj_out.data; p.type = pw.proj_out.type; p.w_rows = E; p.w_cols = 3072; p.expert_bytes = 0;
                p.n = 1; p.xq = ch.xq8; p.bounds = ch.bounds; p.ids = nullptr;
                p.total_rows = T; p.max_rows = T; p.dst = ch.proj_rows; p.ld_dst = E;
                ch.mmq_ctx.run(p, s);
            }
            post_attn_rows_kernel<<<dim3((E + 255) / 256, T), 256, 0, s>>>(ch.proj_rows, pw.taps_post, hid_buf,
                                                                           ch.resid_rows, st.a_rings + (size_t)v * 3 * E,
                                                                           E, pos0, T, boundary ? 1 : 0);
            if (ch.shadow_on && ch.shadow_a)
                if (!ck(cudaMemcpyAsync(ch.shadow_a + (size_t) v * ch.t_cap * E, ch.proj_rows, (size_t) T * E * 4,
                                        cudaMemcpyDeviceToDevice, s), "shadow a", err)) return false;
            mark("post_attn", v);
            int slots2[8];
            int n2 = 0;
            for (int i = 0; i < step.n_blocks; ++i) slots2[n2++] = step.blocks[i];
            if (boundary) slots2[n2++] = -1;
            slots2[n2++] = -2;
            if (!forward_mix_chunk(ch.buf[0], (size_t)T * E, hid_buf, ch.resid_rows, slots2, n2, pw.ffn_res_query, 1,
                                   ch.mix_scratch_rows, ch.mix_out, T, E, s)) { err = "chunk ffn mix"; return false; }
            if (step.msgs) {
                const int fidx[1] = {3};
                const float* fnorms[3] = {pw.ffn_norm, pw.ffn_norm, pw.ffn_norm};
                if (!ctrl_run_chunk(lw.ctrl, fidx, 1, ch.mix_out, 4 * E, 0, ch.msgs + 3 * (size_t)E, 4 * E, fnorms,
                                    ch.mlp_rows, nullptr, nullptr, T, ch.ctrl_rank_rows, ch.ctrl_gf_rows, ch.ctrl_scalars, s, err)) return false;
            } else {
                const float* wf[3] = {pw.ffn_norm, pw.ffn_norm, pw.ffn_norm};
                forward_norm_rows_chunk(ch.mix_out, (size_t)4 * E, 0, ch.mlp_rows, E, 0, wf, 1, T, E, pw.rms_eps, s);
            }
            gemv_f32_rows_kernel<<<dim3(lw.router.n_expert, T), 256, 0, s>>>(ch.mlp_rows, lw.router.w, E, ch.router_rows, lw.router.n_expert);
            if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_IDSCHK", "STRATA_INKLING_MOE_IDSCHK") && v >= 10) {   // the logits' health at the visits around the fault
                static std::vector<float> lg;
                lg.resize(lw.router.n_expert);
                if (!ck(cudaMemcpyAsync(lg.data(), ch.router_rows, lg.size() * 4, cudaMemcpyDeviceToHost, s), "lg probe", err)) return false;
                if (!ck(cudaStreamSynchronize(s), "lg probe sync", err)) return false;
                double mx = 0;
                int nan = 0;
                for (float x : lg) {
                    if (std::isnan(x)) ++nan;
                    if (!std::isnan(x)) mx = std::max(mx, (double) std::fabs(x));
                }
                std::fprintf(stderr, "  [lg] v%d nan %d max %.4f first %.4f %.4f\n", v, nan, mx, lg[0], lg[1]);
            }
            router_select_rows_kernel<<<T, lw.router.n_expert, 0, s>>>(ch.router_rows, lw.router.bias, lw.router.n_expert,
                                                                       k_used, lw.router.expert_scale, ch.ids_rows, ch.weights_rows);
            mark("router", v);
            if (dbg) {   // the mlp rows' health per visit (the grouped-moe bisect)
                static std::vector<float> probe;
                probe.resize(E);
                if (!ck(cudaMemcpyAsync(probe.data(), ch.mlp_rows, E * 4, cudaMemcpyDeviceToHost, s), "mlp probe", err)) return false;
                if (!ck(cudaStreamSynchronize(s), "mlp probe sync", err)) return false;
                double sm = 0;
                int nan = 0;
                for (int i = 0; i < E; ++i) {
                    if (std::isnan(probe[i])) ++nan;
                    sm += (double) probe[i] * probe[i];
                }
                std::fprintf(stderr, "  [mlp] v%d rms %.5f nan %d\n", v, std::sqrt(sm / E), nan);
            }
        } else {
        // ---- the per-token fallback (identical kernels and layouts as forward_token) ----
        for (int t = 0; t < T; ++t) {
            if (!forward_post_attn(pw, ch.attn_out + (size_t)t * 3072, hid_buf + (size_t)t * E, boundary ? 1 : 0, pos0 + t, nullptr,
                                   c.resid, nullptr, st.a_rings + (size_t)v * 3 * E, c.q8_attn, c.attn_f32, s, err)) return false;
            {
                const float* states[8];
                int n = 0;
                for (int i = 0; i < step.n_blocks; ++i) states[n++] = ch.buf[step.blocks[i]] + (size_t)t * E;
                if (boundary) states[n++] = hid_buf + (size_t)t * E;
                states[n++] = c.resid;
                if (!forward_mix(states, n, pw.ffn_res_query, 1, ch.mix_out + (size_t)t * 4 * E, c.mix_scratch, E, 1e-6f, s)) { err = "chunk ffn mix"; return false; }
                if (step.msgs) {
                    if (!forward_controller(lw.ctrl, 3, ch.mix_out + (size_t)t * 4 * E, ch.msgs + (size_t)t * 4 * E + 3 * (size_t)E, pw.ffn_norm, c.mlp_in, c.ctrl_scratch, st.plan, s, err)) return false;
                } else {
                    forward_norm_rows(ch.mix_out + (size_t)t * 4 * E, 1, pw.ffn_norm, c.mlp_in, nullptr, E, pw.rms_eps, s);
                }
            }
            if (!forward_router(lw.router, c.mlp_in, c.ids, c.weights, c.router_logits, st.plan, s, err)) return false;
            if (!ck(cudaMemcpyAsync(ch.mlp_rows + (size_t)t * E, c.mlp_in, E * 4, cudaMemcpyDeviceToDevice, s), "mlp row", err)) return false;
            if (!ck(cudaMemcpyAsync(ch.resid_rows + (size_t)t * E, c.resid, E * 4, cudaMemcpyDeviceToDevice, s), "resid row", err)) return false;
            if (!ck(cudaMemcpyAsync(ch.ids_rows + (size_t)t * k_used, c.ids, 8 * 4, cudaMemcpyDeviceToDevice, s), "ids row", err)) return false;
            if (!ck(cudaMemcpyAsync(ch.weights_rows + (size_t)t * k_used, c.weights, 8 * 4, cudaMemcpyDeviceToDevice, s), "weights row", err)) return false;
        }
        }
                { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("visit ") + std::to_string(v) + " chunk tail: " + cudaGetErrorString(_e); return false; } }
        // the experts for the whole chunk, grouped (M-P2), then the residual conv per token
        mark("moe", v);
        if (!forward_moe_chunk(m.experts(l), ch.mlp_rows, ch.ids_rows, ch.weights_rows, T, k_used, ch.moe_rows,
                               ch.moesc, st.moe, E, s, err, ch.mmq_ctx)) return false;
        mark("experts", v);
        if (ch.shadow_on && ch.shadow_m)
            if (!ck(cudaMemcpyAsync(ch.shadow_m + (size_t) v * ch.t_cap * E, ch.moe_rows, (size_t) T * E * 4,
                                    cudaMemcpyDeviceToDevice, s), "shadow m", err)) return false;
        if (dbg && v >= 0) {   // the expert output's health per visit (the grouped-moe bisect)
            static std::vector<float> probe2;
            probe2.resize(E);
            if (!ck(cudaMemcpyAsync(probe2.data(), ch.moe_rows, E * 4, cudaMemcpyDeviceToHost, s), "moe probe", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "moe probe sync", err)) return false;
            double sm = 0;
            int nan = 0, nan_col = -1;
            for (int i = 0; i < E; ++i) {
                if (std::isnan(probe2[i])) { ++nan; if (nan_col < 0) nan_col = i; }
                sm += (double) probe2[i] * probe2[i];
            }
            std::fprintf(stderr, "  [moeout] v%d rms %.5f nan %d first_col %d\n", v, std::sqrt(sm / E), nan, nan_col);
        }
        const bool rowchk_sync_only = [] { const char* v_ = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_ROWCHK", "STRATA_INKLING_MOE_ROWCHK"); return v_ && v_[0] == '2'; }();
        if (rowchk_sync_only) {   // the bisect: the drain sync alone, no comparison
            if (!ck(cudaStreamSynchronize(s), "rowchk sync-only", err)) return false;
        }
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_ROWCHK", "STRATA_INKLING_MOE_ROWCHK") && !rowchk_sync_only) {
            if (v == 0) {   // the whole visit's rows: grouped vs per-token (the bisect window)
                static MoeScratch* chk = nullptr;
                static float* chk_out = nullptr;
                if (!chk) {
                    chk = moe_scratch_create(E, k_used, err);
                    if (!chk || !ck(cudaMalloc(&chk_out, E * 4), "rowchk out", err)) return false;
                }
                std::vector<float> g((size_t) T * E), p0(E);
                {
                    int32_t dev_ids[8];
                    if (!ck(cudaMemcpyAsync(dev_ids, ch.ids_rows, 32, cudaMemcpyDeviceToHost, s), "rowchk di", err)) return false;
                    if (!ck(cudaStreamSynchronize(s), "rowchk di sync", err)) return false;
                    std::fprintf(stderr, "  [rowchk] v%d device ids0-7: %d %d %d %d %d %d %d %d | host snapshot: %d %d %d %d %d %d %d %d\n", v,
                                 dev_ids[0], dev_ids[1], dev_ids[2], dev_ids[3], dev_ids[4], dev_ids[5], dev_ids[6], dev_ids[7],
                                 moe_chunk_route(ch.moesc, 0), moe_chunk_route(ch.moesc, 1), moe_chunk_route(ch.moesc, 2),
                                 moe_chunk_route(ch.moesc, 3), moe_chunk_route(ch.moesc, 4), moe_chunk_route(ch.moesc, 5),
                                 moe_chunk_route(ch.moesc, 6), moe_chunk_route(ch.moesc, 7));
                }
                if (!ck(cudaMemcpyAsync(g.data(), ch.moe_rows, g.size() * 4, cudaMemcpyDeviceToHost, s), "rowchk g", err)) return false;
                int bad_rows = 0, first_bad = -1;
                double worst = 0;
                for (int t = 0; t < T; ++t) {
                    if (!forward_moe(m.experts(l), ch.mlp_rows + (size_t) t * E, ch.ids_rows + (size_t) t * k_used,
                                     ch.weights_rows + (size_t) t * k_used, k_used, chk_out, chk, s, err)) return false;
                    if (!ck(cudaMemcpyAsync(p0.data(), chk_out, E * 4, cudaMemcpyDeviceToHost, s), "rowchk p", err)) return false;
                    if (!ck(cudaStreamSynchronize(s), "rowchk sync", err)) return false;
                    double mx = 0;
                    for (int i = 0; i < E; ++i) mx = std::max(mx, (double) std::fabs(g[(size_t) t * E + i] - p0[(size_t) i]));
                    if (mx > 1e-4) {
                        ++bad_rows;
                        if (first_bad < 0) first_bad = t;
                        worst = std::max(worst, mx);
                    }
                    if (t == 0)
                        std::fprintf(stderr, "  [rowchk] t0 col2303: grouped %.6e (nan %d) per-token %.6e (nan %d) | maxdiff %.6f\n",
                                     g[2303], (int) std::isnan(g[2303]), p0[2303], (int) std::isnan(p0[2303]), mx);
                }
                std::fprintf(stderr, "  [rowchk] v%d bad rows %d/%d, first %d, worst %.4f\n", v, bad_rows, T, first_bad, worst);
            } else {
                static MoeScratch* chk = nullptr;
                static float* chk_out = nullptr;
                if (!chk) {
                    chk = moe_scratch_create(E, k_used, err);
                    if (!chk || !ck(cudaMalloc(&chk_out, E * 4), "rowchk out", err)) return false;
                }
                std::vector<float> g0(E), p0(E);
                if (!forward_moe(m.experts(l), ch.mlp_rows, ch.ids_rows, ch.weights_rows, k_used, chk_out, chk, s, err)) return false;
                if (!ck(cudaMemcpyAsync(g0.data(), ch.moe_rows, E * 4, cudaMemcpyDeviceToHost, s), "rowchk g", err)) return false;
                if (!ck(cudaMemcpyAsync(p0.data(), chk_out, E * 4, cudaMemcpyDeviceToHost, s), "rowchk p", err)) return false;
                if (!ck(cudaStreamSynchronize(s), "rowchk sync", err)) return false;
                double mx = 0;
                for (int i = 0; i < E; ++i) mx = std::max(mx, (double) std::fabs(g0[i] - p0[i]));
                std::fprintf(stderr, "  [rowchk] v%lld max|grouped-pertoken| = %.6f (g0 %.5f %.5f | p0 %.5f %.5f)\n",
                             v, mx, g0[0], g0[1], p0[0], p0[1]);
                int gw = -1;
                const char* gname = nullptr;
                if (!moe_chunk_check_guards(ch.moesc, &gw, &gname, s, err)) {
                    std::fprintf(stderr, "  [rowchk] v%d GUARD TRIPPED: %s overwritten\n", v, gname ? gname : "?");
                    return false;
                }
            }
        }
        // the residual conv for all rows (the chunk's own expert rows; the ring refresh below)
        forward_ffn_post_rows(ch.moe_rows, pw.taps_ffn_post, ch.resid_rows, st.m_rings + (size_t)v * 3 * E,
                              out_buf, nullptr, pos0, T, E, s);
        if (tap && (v == 5 || v == 23 || v == 41))
            for (int t = 0; t < T; ++t)
                hooks->tap(hooks->ctx, v, out_buf + (size_t) t * E, pos0 + t, s);
        for (int t = std::max(0, T - 3); t < T; ++t) {   // the ring refresh: the last three rows
            const int p = pos0 + t;
            if (p >= 0)
                if (!ck(cudaMemcpyAsync(st.m_rings + (size_t)v * 3 * E + (size_t)(p % 3) * E,
                                        ch.moe_rows + (size_t)t * E, E * 4, cudaMemcpyDeviceToDevice, s),
                        "chunk ring", err)) return false;
        }
        { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("visit ") + std::to_string(v) + " chunk moe: " + cudaGetErrorString(_e); return false; } }
        if (vdumpf) {
            const int widths[7] = {E, 3072, E, E, 3072, 384, 24};
            const void* srcs[7] = {hid_buf, ch.attn_out, ch.mlp_rows, out_buf, ch.qf, ch.sr, ch.sink};
            const bool ish[7] = {false, true, false, false, false, false, false};
            if (vrow_f.size() < (size_t)3072) { vrow_f.resize(3072); vrow_h.resize(3072); }
            for (int which = 0; which < 7; ++which) {
                const int rows2[2] = {0, T - 1};
                int32_t hdr[3] = {pos0, T, v};
                for (int r2 = 0; r2 < 2; ++r2) {
                    const void* p_ = (const uint8_t*)srcs[which] + (size_t)rows2[r2] * widths[which] * (ish[which] ? 2 : 4);
                    if (ish[which]) {
                        if (!ck(cudaMemcpyAsync(vrow_h.data(), p_, (size_t)widths[which] * 2, cudaMemcpyDeviceToHost, s), "vdump h", err)) return false;
                        if (!ck(cudaStreamSynchronize(s), "vdump h sync", err)) return false;
                        std::fwrite(hdr, 4, 3, vdumpf);
                        std::fwrite(vrow_h.data(), 2, widths[which], vdumpf);
                    } else {
                        if (!ck(cudaMemcpyAsync(vrow_f.data(), p_, (size_t)widths[which] * 4, cudaMemcpyDeviceToHost, s), "vdump f", err)) return false;
                        if (!ck(cudaStreamSynchronize(s), "vdump f sync", err)) return false;
                        std::fwrite(hdr, 4, 3, vdumpf);
                        std::fwrite(vrow_f.data(), 4, widths[which], vdumpf);
                    }
                }
            }
            std::fflush(vdumpf);
        }
        if (pdumpf && v == 0) {   // visit 0's page 0 after this chunk's preps: the bits the FA2 reads
            static void* page0_slot = nullptr;   // pinned: the device page pointer lands here
            static uint8_t* page_buf = nullptr;
            if (!page_buf) {
                if (!ck(cudaHostAlloc(&page0_slot, 8, cudaHostAllocDefault), "pdump ptr", err)) return false;
                if (!ck(cudaHostAlloc((void**)&page_buf, sizeof(strata::kernels::KvPageQ8SoA), cudaHostAllocDefault), "pdump buf", err)) return false;
            }
            strata::kernels::KvPageQ8SoA* const* tbl = sess.writable_table(v);
            if (!ck(cudaMemcpyAsync(page0_slot, tbl, 8, cudaMemcpyDeviceToHost, s), "pdump ptr cp", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "pdump ptr sync", err)) return false;
            if (!ck(cudaMemcpyAsync(page_buf, *(strata::kernels::KvPageQ8SoA**)page0_slot, sizeof(strata::kernels::KvPageQ8SoA), cudaMemcpyDeviceToHost, s), "pdump page cp", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "pdump page sync", err)) return false;
            const int32_t hdr[4] = {pos0, T, v, (int32_t)sizeof(strata::kernels::KvPageQ8SoA)};
            std::fwrite(hdr, 4, 4, pdumpf);
            std::fwrite(page_buf, 1, sizeof(strata::kernels::KvPageQ8SoA), pdumpf);
            std::fflush(pdumpf);
        }
        mark("tail", v);
    }
    // 2) the output stage, for the LAST token only (the feed's earlier logits are unused; the last one
    //    predicts the first generated token) - unless logits_all asks for the draft-verify form
    if (logits_all) {
        const VisitStep& last = plan.back();
        const int64_t V = g.n_vocab;
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_VERIFY_DUMP", "STRATA_INKLING_VERIFY_DUMP")) {   // the states' identity: X0 or the final?
            std::vector<float> st_row(E), x0_row(E);
            const float* x0 = ch.buf[0];
            for (int t = 0; t < 2 && t < T; ++t) {
                const float* statesL = ch.buf[last.blocks[last.n_blocks - 1]] + (size_t) t * E;
                const float* outb = ch.buf[last.out_buf] + (size_t) t * E;
                if (!ck(cudaMemcpyAsync(st_row.data(), statesL, E * 4, cudaMemcpyDeviceToHost, s), "vdump s", err)) return false;
                if (!ck(cudaMemcpyAsync(x0_row.data(), outb, E * 4, cudaMemcpyDeviceToHost, s), "vdump x", err)) return false;
                if (!ck(cudaStreamSynchronize(s), "vdump sync", err)) return false;
                double d = 0, n = 0;
                for (int i = 0; i < E; ++i) { d += (double) std::fabs(st_row[i] - x0_row[i]); n += (double) std::fabs(x0_row[i]); }
                std::fprintf(stderr, "  [vdump] t%d: laststate vs outbuf mean|diff| %.5f (outbuf norm %.5f) blocks:", t, d / E, n / E);
                for (int i = 0; i < last.n_blocks; ++i) std::fprintf(stderr, " %d", last.blocks[i]);
                std::fprintf(stderr, " out %d\n", last.out_buf);
            }
        }
        for (int t = 0; t < T; ++t) {
            const float* states[8];
            int n = 0;
            for (int i = 0; i < last.n_blocks; ++i) states[n++] = ch.buf[last.blocks[i]] + (size_t) t * E;
            states[n++] = ch.buf[last.out_buf] + (size_t) t * E;
            if (!forward_mix(states, n, m.output_res_query(), 1, c.mix_out, c.mix_scratch, E, 1e-6f, s)) { err = "chunk output mix"; return false; }
            forward_norm_rows(c.mix_out, 1, m.output_norm(), c.final_f32, nullptr, E, g.rms_eps, s);
            if (tap) hooks->tap(hooks->ctx, g.n_visits(), c.final_f32, pos0 + t, s);
            forward_lin(m.head(), c.final_f32, c.logits, c.q8_final, s);
            softcap_kernel<<<(V + 255) / 256, 256, 0, s>>>(c.logits, V, 30.0f);
            if (!ck(cudaMemcpyAsync(logits_all + (size_t) t * V, c.logits, V * 4, cudaMemcpyDeviceToHost, s), "chunk logits all", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "chunk logits all sync", err)) return false;
        }
        st.pos += T;
        return true;
    }
    {
        const VisitStep& last = plan.back();
        // with a drafter attached every token's final-norm state is a tap; the head stays on the
        // LAST row only (the mix+norm per token is two small launches next to the head's product)
        if (tap) {
            for (int t = 0; t < T; ++t) {
                const float* states[8];
                int n = 0;
                for (int i = 0; i < last.n_blocks; ++i) states[n++] = ch.buf[last.blocks[i]] + (size_t) t * E;
                states[n++] = ch.buf[last.out_buf] + (size_t) t * E;
                if (!forward_mix(states, n, m.output_res_query(), 1, c.mix_out, c.mix_scratch, E, 1e-6f, s)) { err = "chunk output mix"; return false; }
                forward_norm_rows(c.mix_out, 1, m.output_norm(), c.final_f32, nullptr, E, g.rms_eps, s);
                hooks->tap(hooks->ctx, g.n_visits(), c.final_f32, pos0 + t, s);
            }
        }
        const float* states[8];
        int n = 0;
        for (int i = 0; i < last.n_blocks; ++i) states[n++] = ch.buf[last.blocks[i]] + (size_t)(T - 1) * E;
        states[n++] = ch.buf[last.out_buf] + (size_t)(T - 1) * E;
        if (!tap) {
            if (!forward_mix(states, n, m.output_res_query(), 1, c.mix_out, c.mix_scratch, E, 1e-6f, s)) { err = "chunk output mix"; return false; }
            forward_norm_rows(c.mix_out, 1, m.output_norm(), c.final_f32, nullptr, E, g.rms_eps, s);
        }
        if (kernels::ink2_gemv_type_ok(m.head().type)) {
            kernels::native_quantize_q8_1(c.final_f32, c.q8_final, E, 1, s);
            kernels::Ink2Mats mats;
            kernels::ink2_gemv_push(&mats, m.head().type, m.head().data, c.q8_final, c.logits, E, m.head().n_out);
            kernels::ink2_gemv_multi(mats, E, s);
        } else {
            forward_lin(m.head(), c.final_f32, c.logits, c.q8_final, s);
        }
        softcap_kernel<<<(g.n_vocab + 255) / 256, 256, 0, s>>>(c.logits, g.n_vocab, 30.0f);
        { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("chunk head: ") + cudaGetErrorString(_e); return false; } }
        if (!ck(cudaMemcpyAsync(logits_out, c.logits, (size_t)g.n_vocab * 4, cudaMemcpyDeviceToHost, s), "chunk logits", err)) return false;
        if (!ck(cudaStreamSynchronize(s), "chunk sync", err)) return false;
    }
    st.pos += T;
    return true;
}


namespace {
double g_stream_ms = 0;   // STRATA_INKLING_TIMING=1: the token's time on the stream (start to end event)
cudaEvent_t g_tok_ev[2] = {nullptr, nullptr};
bool g_tok_timing = INKLING2MINI_GETENV("STRATA_INKLING2MINI_TIMING", "STRATA_INKLING_TIMING") != nullptr;
}

/// STRATA_INKLING_TIMING=1: the last token's span on its stream (all of the token's work back to back).
double forward_stream_ms() { return g_stream_ms; }

// STRATA_INKLING_TIMING=1 without the graph: the LAST visit's stage times (events around each stage),
// reported x 48 by the entry - which stage grows with the context.
constexpr int kStages = 6;
const char* const kStageNames[kStages] = {"inputs(mix+ctrl)", "projections", "attention", "post-attn", "mlp-in(mix+ctrl)", "experts+router"};
cudaEvent_t g_st_ev[2 * kStages];
double g_st_ms[kStages] = {};
int g_st_visit = -1;
void stage_mark(int k, bool start, cudaStream_t st) {
    if (!g_tok_timing) return;   // the callers test g_capturing (g_st_visit stays -1 under capture)
    if (!g_st_ev[0]) for (cudaEvent_t& e : g_st_ev) cudaEventCreate(&e);
    cudaEventRecord(g_st_ev[2 * k + (start ? 0 : 1)], st);
}

bool g_capturing = false;   // a graph is being captured: no events, no host reads
void forward_set_capturing(bool on) { g_capturing = on; }
bool forward_capturing() { return g_capturing; }

// One token's stream work: the embedding row (the pinned host row is copied in), the 48 visits, the head;
// the logits stay in c.logits. `posp` (a captured graph): the kernels take the position from device memory
// and the pinned position is copied in first; else st.pos is the position.
bool token_body(const Inkling2Model& m, ForwardState& st, int token, const int* posp, void* stream_, std::string& err,
                const ForwardHooks* hooks) {
    const Geometry& g = m.pack().geo();
    const int E = g.n_embd;
    cudaStream_t s = (cudaStream_t)stream_;
    ChainScratch& c = *st.chain;
    if (posp && !ck(cudaMemcpyAsync(c.pos_dev, c.pos_pin, 4, cudaMemcpyHostToDevice, s), "position", err)) return false;
    Session& sess = st.sess;
    static thread_local std::vector<VisitStep> plan;
    static thread_local const Geometry* plan_geo = nullptr;
    if (plan_geo != &g) { plan = walk_plan(g); plan_geo = &g; }
    const bool tap = hooks && hooks->set();
    if (tap && hooks->begin) hooks->begin(hooks->ctx, 1, st.pos, s);
    // 0) the embedding row (IQ4_XS on the device) -> x0 = rms_norm(row, token_embd_norm)
    {
        const PostAttnWeights& w0 = m.layer(0).post;
        // the embedding row (dequantized into pinned memory by the entry) uploaded; a captured graph's copy
        // node reads the pinned row at replay
        (void)token;
        if (!ck(cudaMemcpyAsync(c.embd_row, c.embd_pin, (size_t)E * 4, cudaMemcpyHostToDevice, s), "embedding row", err)) return false;
        rms_norm_kernel<<<1, 256, 0, s>>>(c.embd_row, w0.embd_norm, st.buf[ForwardState::X0], nullptr, E, w0.rms_eps);
    }
    // 1) the 48 visits in walk order
    for (const VisitStep& step : plan) {
        const int v = step.visit, l = step.layer;
        const LayerWeights& lw = m.layer(l);
        const DenseAttnWeights& aw = lw.attn;
        const PostAttnWeights& pw = lw.post;
        const bool full = lw.full;
        const float* hid = st.buf[step.hid_buf];
        if (g_tok_timing && !g_capturing && v == plan.size() - 1) {   // the last visit: stage events, read by the entry
            g_st_visit = v;
            for (int k = 0; k < kStages; ++k) g_st_ms[k] = 0;
            stage_mark(0, true, s);
        }
        // the DFlash2 taps: POST-residual visit features (the visits 5/23/41 out_bufs), tapped
        // AFTER forward_ffn_post below - the pre-visit hid captured the wrong side (the
        // acceptance-killer the PR 33049 analysis flagged)
        // ---- the attention's inputs: [blocks..., hid] mixed with attn_res_query, controlled on loop
        // passes > 0, normed (one norm on SWA layers without messages, per-input norms otherwise) ----
        const float* norms[3] = {aw.norm_q, aw.norm_k, aw.norm_v};
        const float* xin[3] = {c.in[0], c.in[1], c.in[2]};
        if (aw.n_res_q == 0) {
            forward_norm_rows(hid, 1, aw.norm_q, c.in[0], nullptr, E, aw.rms_eps, s);
            xin[1] = xin[2] = xin[0];
        } else {
            const float* states[8];
            for (int i = 0; i < step.n_blocks; ++i) states[i] = st.buf[step.blocks[i]];
            states[step.n_blocks] = hid;
            if (!forward_mix(states, step.n_blocks + 1, aw.res_query, aw.n_res_q, c.mix_out, c.mix_scratch, E, 1e-6f, s)) { err = "mix"; return false; }
            if (!step.msgs) {
                if (full) {
                    for (int j = 0; j < 3; ++j) forward_norm_rows(c.mix_out + (size_t)j * E, 1, norms[j], c.in[j], nullptr, E, aw.rms_eps, s);
                } else {
                    forward_norm_rows(c.mix_out, 1, aw.norm_q, c.in[0], nullptr, E, aw.rms_eps, s);
                    xin[1] = xin[2] = xin[0];
                }
            } else {
                // messages = mix of the previous pass's two banks with the layer's four stream queries
                const float* banks[2] = {st.buf[step.bank[0]], st.buf[step.bank[1]]};
                if (!forward_mix(banks, 2, m.msg_query(l, 0), 4, c.msgs, c.mix_scratch, E, 1e-6f, s)) { err = "msg mix"; return false; }
                if (!forward_controller3(lw.ctrl, c.mix_out, c.msgs, norms, c.in[0], full, c.ctrl_scratch, s, err)) return false;
            }
        }
#define INK_STEP(what) do { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("visit ") + std::to_string(v) + " " what ": " + cudaGetErrorString(_e); return false; } } while (0)
        INK_STEP("inputs");
        if (v == g_st_visit) { stage_mark(0, false, s); stage_mark(1, true, s); }
        // ---- projections (+ the full layers' dynamic taps) ----
        float *dyn_k = full ? c.dyn_k : nullptr, *dyn_v = full ? c.dyn_v : nullptr;
        if (!forward_dense_project(aw, xin[0], xin[1], xin[2], 1, c.y_q, c.y_k, c.y_v, c.y_rel, c.y_gate, c.y_sink,
                                   c.q8_dense, s, err, dyn_k, dyn_v)) return false;
        // ---- attention on the visit's own rings and pages ----
        strata::kernels::inkling2_attn_prep_pos(c.y_q, c.y_k, c.y_v, c.y_rel, c.y_sink, aw.taps_k, aw.taps_v, dyn_k, dyn_v,
                                            aw.q_clip, aw.rel_clip, sess.visit_conv_ring_k(v), sess.visit_conv_ring_v(v),
                                            sess.writable_table(v), st.pos, !full, c.qf, c.sr, c.sink_out,
                                            g.qk_clip, g.rel_clip, g.log_alpha, g.log_floor, posp, s);
        INK_STEP("dense");
        if (v == g_st_visit) { stage_mark(1, false, s); stage_mark(2, true, s); }
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_QK", "STRATA_INKLING_QK")) {
            cudaDeviceSynchronize();
            auto st_dbg = [&](const char* what, const void* dev, int n) {
                std::vector<float> h(n);
                if (n == 24 * 128 && what[0] == 'a') { std::vector<uint16_t> h16(n); cudaMemcpy(h16.data(), dev, n * 2, cudaMemcpyDeviceToHost); for (int i = 0; i < n; ++i) h[i] = __half2float(__ushort_as_half(h16[i])); }
                else cudaMemcpy(h.data(), dev, (size_t)n * 4, cudaMemcpyDeviceToHost);
                double sum = 0, ab = 0; for (float x : h) { sum += x; ab += std::fabs(x); }
                std::printf("    STAGE v%d %-9s n=%d sum=%.6f abs=%.6f first=%.6f %.6f\n", v, what, n, sum, ab, h[0], h[1]);
            };
            st_dbg("gate", c.y_gate, 3072);
            st_dbg("sink", c.sink_out, 24);
            st_dbg("rel_", c.sr, 24 * 16);
            std::vector<float> qf(24 * 128);
            cudaMemcpy(qf.data(), c.qf, qf.size() * 4, cudaMemcpyDeviceToHost);
            strata::kernels::KvPageQ8SoA page{};
            cudaMemcpy(&page, sess.writable_table(v)[full ? (st.pos >> 6) : ((st.pos >> 6) & 15)], sizeof(page), cudaMemcpyDeviceToHost);
            const int ti = st.pos & 63;
            double sq = 0, sk = 0, aq = 0, ak = 0;
            for (float x : qf) { sq += x; aq += std::fabs(x); }
            std::vector<float> kd(1024);
            for (int g = 0; g < 8; ++g) for (int w = 0; w < 32; ++w) {
                const float d = __half2float(__ushort_as_half(page.k_d[g][ti][w >> 3]));
                for (int u = 0; u < 4; ++u) { const float x = d * (int8_t)((page.k_qs[g][ti][w] >> (8 * u)) & 0xff); kd[g * 128 + w * 4 + u] = x; sk += x; ak += std::fabs(x); }
            }
            std::vector<float> vd(1024);
            double sv = 0, av = 0;
            for (int g = 0; g < 8; ++g) for (int w = 0; w < 32; ++w) {
                const float d = __half2float(__ushort_as_half(page.v_d[g][ti][w >> 3]));
                for (int u = 0; u < 4; ++u) { const float x = d * (int8_t)((page.v_qs[g][ti][w] >> (8 * u)) & 0xff); vd[g * 128 + w * 4 + u] = x; sv += x; av += std::fabs(x); }
            }
            std::printf("    QK v%d: Qcur sum=%.6f abs=%.6f first=%.6f %.6f %.6f | Kcur sum=%.6f abs=%.6f first=%.6f %.6f %.6f | Vcur sum=%.6f abs=%.6f first=%.6f %.6f %.6f\n", v, sq, aq, qf[0], qf[1], qf[2], sk, ak, kd[0], kd[1], kd[2], sv, av, vd[0], vd[1], vd[2]);
        }
        const int splits = decode_splits(st.pos + 1, g.n_head);
        // a SWA visit attends at most 1024 tokens: more splits than that only write partial rows the
        // final reduce then folds for nothing (measured: 96 MiB of dead partial traffic a token at 200K)
        const int v_splits = full ? splits : std::min(splits, 16);
        float* parts = sess.parts_scratch(splits);
        strata::kernels::inkling2_attn_decode_gate_f32_pos(c.qf, m.rel_table(l), c.sr, c.sink_out, c.y_gate, sess.writable_table(v),
                                              c.attn_out, parts + (size_t)v * 24 * splits,
                                              parts + (size_t)48 * 24 * splits + (size_t)v * 24 * splits,
                                              parts + (size_t)2 * 48 * 24 * splits + (size_t)v * 24 * splits * 128,
                                              st.pos, st.pos + 1, !full, v_splits, posp, sess.bias_scratch(), s);
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_QK", "STRATA_INKLING_QK")) {
            cudaDeviceSynchronize();
            std::vector<uint16_t> h16(24 * 128); std::vector<float> h(24 * 128);
            cudaMemcpy(h16.data(), c.attn_out, h16.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < h16.size(); ++i) h[i] = __half2float(__ushort_as_half(h16[i]));
            double sum = 0, ab = 0; for (float x : h) { sum += x; ab += std::fabs(x); }
            std::printf("    STAGE v%d %-9s n=%d sum=%.6f abs=%.6f first=%.6f %.6f\n", v, "att", 3072, sum, ab, h[0], h[1]);
        }
        INK_STEP("attention");
        if (v == g_st_visit) { stage_mark(2, false, s); stage_mark(3, true, s); }
        // ---- post-attention: wo, residual conv, the block boundary -> resid (= the MLP's residual input) ----
        const bool boundary = (l % 6 == 0);
        if (!forward_post_attn(pw, c.attn_out, hid, boundary ? 1 : 0, st.pos, posp, c.resid, nullptr, st.a_rings + (size_t)v * 3 * E,
                               c.q8_attn, c.attn_f32, s, err)) return false;
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_QK", "STRATA_INKLING_QK")) {
            cudaDeviceSynchronize();
            auto st_dbg = [&](const char* what, const void* dev, int n) {
                std::vector<float> h(n); cudaMemcpy(h.data(), dev, (size_t)n * 4, cudaMemcpyDeviceToHost);
                double sum = 0, ab = 0; for (float x : h) { sum += x; ab += std::fabs(x); }
                std::printf("    STAGE v%d %-9s n=%d sum=%.6f abs=%.6f first=%.6f %.6f\n", v, what, n, sum, ab, h[0], h[1]);
            };
            st_dbg("resid", c.resid, E);
        }
        INK_STEP("post-attn");
        if (v == g_st_visit) { stage_mark(3, false, s); stage_mark(4, true, s); }
        // ---- MLP input: [blocks (with this visit's input at a boundary)..., resid] mixed with
        // ffn_res_query, controlled on loop passes > 0, normed with ffn_norm ----
        {
            const float* states[8];
            int n = 0;
            for (int i = 0; i < step.n_blocks; ++i) states[n++] = st.buf[step.blocks[i]];
            if (boundary) states[n++] = hid;
            states[n++] = c.resid;
            if (!forward_mix(states, n, pw.ffn_res_query, 1, c.mix_out, c.mix_scratch, E, 1e-6f, s)) { err = "ffn mix"; return false; }
            if (step.msgs) {
                if (!forward_controller(lw.ctrl, 3, c.mix_out, c.msgs + 3 * (size_t)E, pw.ffn_norm, c.mlp_in, c.ctrl_scratch, st.plan, s, err)) return false;
            } else {
                forward_norm_rows(c.mix_out, 1, pw.ffn_norm, c.mlp_in, nullptr, E, pw.rms_eps, s);
            }
        }
        INK_STEP("mlp input");
        if (v == g_st_visit) { stage_mark(4, false, s); stage_mark(5, true, s); }
        // ---- router, experts, the expert output's residual conv, the layer residual -> out_buf ----
        if (!forward_router(lw.router, c.mlp_in, c.ids, c.weights, c.router_logits, st.plan, s, err)) return false;
        if (const char* vv = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VSM_V", "STRATA_VSM_V"); vv && atoi(vv) == v) {   // the verify bisect's solo anchor
            float lg[128], mi[3], w8[8]; int32_t id8[8];
            cudaMemcpy(lg, c.router_logits, 512, cudaMemcpyDeviceToHost);
            cudaMemcpy(mi, c.mlp_in, 12, cudaMemcpyDeviceToHost);
            cudaMemcpy(w8, c.weights, 32, cudaMemcpyDeviceToHost);
            cudaMemcpy(id8, c.ids, 32, cudaMemcpyDeviceToHost);
            double sm = 0; for (int i = 0; i < 128; ++i) sm += lg[i];
            std::printf("    [solo v%d] mlp %.7f %.7f %.7f | rlog %.7f %.7f %.7f | sum128 %.7f | ids %d %d %d %d %d %d %d %d | w %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f\n",
                        v, mi[0], mi[1], mi[2], lg[0], lg[1], lg[2], sm, id8[0], id8[1], id8[2], id8[3], id8[4], id8[5], id8[6], id8[7],
                        w8[0], w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7]);
        }
        if (!forward_moe(m.experts(l), c.mlp_in, c.ids, c.weights, g.n_used, c.moe_out, st.moe, s, err)) return false;
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_QK", "STRATA_INKLING_QK")) {
            cudaDeviceSynchronize();
            if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_ROUTER", "STRATA_INKLING_ROUTER")) { std::vector<int32_t> ids(8); std::vector<float> w(8); cudaMemcpy(ids.data(), c.ids, 32, cudaMemcpyDeviceToHost); cudaMemcpy(w.data(), c.weights, 32, cudaMemcpyDeviceToHost);
                std::printf("    STAGE v%d picks", v); for (int i = 0; i < 8; ++i) std::printf(" %d:%.4f", ids[i], w[i]); std::printf("\n"); }
            if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_QK", "STRATA_INKLING_QK")) {
                cudaDeviceSynchronize();
                std::vector<float> h(E); cudaMemcpy(h.data(), c.mlp_in, E * 4, cudaMemcpyDeviceToHost);
                double sum = 0, ab = 0; for (float x : h) { sum += x; ab += std::fabs(x); }
                std::printf("    STAGE v%d %-9s n=%d sum=%.6f abs=%.6f first=%.6f %.6f\n", v, "mlp_in", E, sum, ab, h[0], h[1]);
            }
            std::vector<float> h(E); cudaMemcpy(h.data(), c.moe_out, E * 4, cudaMemcpyDeviceToHost);
            double sum = 0, ab = 0; for (float x : h) { sum += x; ab += std::fabs(x); }
            std::printf("    STAGE v%d %-9s n=%d sum=%.6f abs=%.6f first=%.6f %.6f\n", v, "moe_out", E, sum, ab, h[0], h[1]);
        }
        INK_STEP("moe");
        forward_ffn_post(pw, c.moe_out, c.resid, st.pos, posp, st.m_rings + (size_t)v * 3 * E, st.buf[step.out_buf], s);
        INK_STEP("ffn-post");
        if (tap && (v == 5 || v == 23 || v == 41))
            hooks->tap(hooks->ctx, v, st.buf[step.out_buf], st.pos, s);
        if (v == g_st_visit) stage_mark(5, false, s);
        if (const char* vp = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VISIT", "STRATA_INKLING_VISIT"); vp && atoi(vp) == v) {
            auto rms_of = [&](const float* p, const char* what) {
                std::vector<float> r(E); cudaMemcpy(r.data(), p, E * 4, cudaMemcpyDeviceToHost);
                double s2 = 0; for (int i = 0; i < E; ++i) s2 += (double)r[i] * r[i];
                std::printf("    v%d %s: rms %.4f first3 %.5f %.5f %.5f\n", v, what, std::sqrt(s2 / E), r[0], r[1], r[2]);
            };
            rms_of(hid, "hid");
            if (step.msgs) {
                rms_of(c.mix_out, "mix_out");
                for (int q4 = 0; q4 < 4; ++q4) { char w[16]; snprintf(w, 16, "msgs%d", q4); rms_of(c.msgs + (size_t)q4 * E, w); }
                rms_of(c.in[0], "in0"); rms_of(c.in[1], "in1"); rms_of(c.in[2], "in2");
            }
        }
        if (const char* dump = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DUMP", "STRATA_INKLING_DUMP")) {
            // per visit, appended to the dump file for chain_gold_test: the three normed input rows
            // (the chain's actual Q8_1 inputs, so a host norm's 1e-7 cannot flip a tie) and the output
            std::vector<float> row(4 * E);
            cudaMemcpy(row.data(), xin[0], E * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(row.data() + E, xin[1], E * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(row.data() + 2 * E, xin[2], E * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(row.data() + 3 * E, st.buf[step.out_buf], E * 4, cudaMemcpyDeviceToHost);
            if (FILE* f = fopen(dump, "ab")) { fwrite(row.data(), 4, row.size(), f); fclose(f); }
        }
    }
    // 2) the output: [blocks..., final] mixed with output_res_query, normed, the head, the softcap
    {
        const VisitStep& last = plan.back();
        const float* states[8];
        int n = 0;
        for (int i = 0; i < last.n_blocks; ++i) states[n++] = st.buf[last.blocks[i]];
        states[n++] = st.buf[last.out_buf];
        if (!forward_mix(states, n, m.output_res_query(), 1, c.mix_out, c.mix_scratch, E, 1e-6f, s)) { err = "output mix"; return false; }
        forward_norm_rows(c.mix_out, 1, m.output_norm(), c.final_f32, nullptr, E, g.rms_eps, s);
        if (tap) hooks->tap(hooks->ctx, g.n_visits(), c.final_f32, st.pos, s);
        if (const char* dump = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DUMP", "STRATA_INKLING_DUMP")) {
            std::vector<float> row(E);
            cudaMemcpy(row.data(), c.final_f32, E * 4, cudaMemcpyDeviceToHost);
            if (FILE* f = fopen(dump, "ab")) { fwrite(row.data(), 4, E, f); fclose(f); }
        }
        if (const char* vv = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VSM_V", "STRATA_VSM_V"); vv && atoi(vv) == 47) {
            float f[4];
            cudaMemcpy(f, c.final_f32, 16, cudaMemcpyDeviceToHost);
            std::printf("    [solo fin] %.7f %.7f %.7f %.7f\n", f[0], f[1], f[2], f[3]);
        }
        if (kernels::ink2_gemv_type_ok(m.head().type)) {   // the head: one launch, a warp a row
            kernels::native_quantize_q8_1(c.final_f32, c.q8_final, E, 1, s);
            kernels::Ink2Mats mats;
            kernels::ink2_gemv_push(&mats, m.head().type, m.head().data, c.q8_final, c.logits, E, m.head().n_out);
            kernels::ink2_gemv_multi(mats, E, s);
        } else {
            forward_lin(m.head(), c.final_f32, c.logits, c.q8_final, s);
        }
        softcap_kernel<<<(g.n_vocab + 255) / 256, 256, 0, s>>>(c.logits, g.n_vocab, 30.0f);
        { const cudaError_t _e = cudaGetLastError(); if (_e != cudaSuccess) { err = std::string("head: ") + cudaGetErrorString(_e); return false; } }
    }
#undef INK_STEP
    return true;
}

bool forward_token(const Inkling2Model& m, ForwardState& st, int token, float* logits_out,
                   void* stream_, std::string& err, const ForwardHooks* hooks) {    const Geometry& g = m.pack().geo();
    // the token's embedding row, dequantized on the host into pinned memory
    if (!m.pack().embedding_row_f32(token, st.chain->embd_pin, err)) return false;
    const int splits = decode_splits(st.pos + 1, g.n_head);
    const bool debug = hooks || st.graph_replay_broken || INKLING2MINI_GETENV("STRATA_INKLING2MINI_QK", "STRATA_INKLING_QK") || INKLING2MINI_GETENV("STRATA_INKLING2MINI_ROUTER", "STRATA_INKLING_ROUTER") ||
                       INKLING2MINI_GETENV("STRATA_INKLING2MINI_DUMP", "STRATA_INKLING_DUMP") || INKLING2MINI_GETENV("STRATA_INKLING2MINI_LOOP_TRACE", "STRATA_INKLING_TRACE") ||
                       INKLING2MINI_GETENV("STRATA_INKLING2MINI_VISIT", "STRATA_INKLING_VISIT") || INKLING2MINI_GETENV("STRATA_INKLING2MINI_LOOP_NO_GRAPH", "STRATA_INKLING_NO_GRAPH");
    cudaStream_t s = stream_ ? (cudaStream_t)stream_ : explicit_stream(nullptr);
    if (g_tok_timing && !g_tok_ev[0]) { cudaEventCreate(&g_tok_ev[0]); cudaEventCreate(&g_tok_ev[1]); }
    if (g_tok_timing) cudaEventRecord(g_tok_ev[0], s);
    bool ok;
    if (debug) {
        ok = token_body(m, st, token, nullptr, s, err, hooks);
        if (ok) ok = ck(cudaMemcpyAsync(st.chain->logits_pin, st.chain->logits, (size_t)g.n_vocab * 4, cudaMemcpyDeviceToHost, s), "logits", err);
    } else {
        // one captured graph per split count (the only launch parameter that changes with the position);
        // the kernels read the position from device memory, the embedding row and the position come from
        // pinned memory the graph copies at replay
        if (!st.graphs) st.graphs = new std::vector<cudaGraphExec_t>((size_t)decode_splits(1 << 30) + 1, nullptr);   // one a split count
        cudaGraphExec_t& ge = (*st.graphs)[(size_t)splits];
        if (!ge) {
            if (!ck(cudaStreamSynchronize(s), "capture sync", err)) return false;
            st.sess.parts_scratch(decode_splits(1 << 30));          // nothing may allocate under capture
            *st.chain->pos_pin = st.pos;
            forward_set_capturing(true);
            const bool started = ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture begin", err);
            bool body = false;
            if (started) body = token_body(m, st, token, st.chain->pos_dev, s, err, nullptr);
            cudaGraph_t graph = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(s, &graph);
            forward_set_capturing(false);
            if (!started || !body || ce != cudaSuccess) {
                if (graph) cudaGraphDestroy(graph);
                if (err.empty()) err = std::string("capture: ") + cudaGetErrorString(ce);
                return false;
            }
            const cudaError_t ie = cudaGraphInstantiate(&ge, graph, 0);
            cudaGraphDestroy(graph);
            if (!ck(ie, "graph instantiate", err)) return false;
        }
        *st.chain->pos_pin = st.pos;
        ok = ck(cudaGraphLaunch(ge, s), "graph launch", err);
        if (ok) ok = ck(cudaMemcpyAsync(st.chain->logits_pin, st.chain->logits, (size_t)g.n_vocab * 4, cudaMemcpyDeviceToHost, s), "logits", err);
    }
    if (g_tok_timing) cudaEventRecord(g_tok_ev[1], s);
    if (ok) ok = ck(cudaStreamSynchronize(s), "forward sync", err);
    if (!ok && !debug && st.graphs && err.find("illegal memory access") != std::string::npos
             && !st.graph_replay_broken) {
        // this ROCm's graph replay faults: a context-fatal IMA on the 2nd replay of the decode
        // exec. The context is poisoned - THIS request cannot continue; the state permanently
        // switches to eager decode (the execs are destroyed so the next request starts eager:
        // no replay, no fault).
        std::fprintf(stderr, "inkling2: graph replay fault (%s): the engine decodes eager from here\n", err.c_str());
        for (auto& g2 : *st.graphs) if (g2) { cudaGraphExecDestroy(g2); g2 = nullptr; }
        st.graph_replay_broken = true;
        st.pos -= 1;   // rewind the token the faulted replay claimed
    }

    if (ok) std::memcpy(logits_out, st.chain->logits_pin, (size_t) g.n_vocab * 4);   // both branches stage
                     // the D2H into logits_pin; without this hand-off the caller's buffer stays zeroed
    if (g_tok_timing) { float ms = 0; cudaEventElapsedTime(&ms, g_tok_ev[0], g_tok_ev[1]); g_stream_ms = ms; }
    if (ok && g_tok_timing && !g_capturing && g_st_visit >= 0) {   // one report a token (the last visit)
        g_st_visit = -1;
        double tot = 0;
        for (int k = 0; k < kStages; ++k) { float ms = 0; cudaEventElapsedTime(&ms, g_st_ev[2 * k], g_st_ev[2 * k + 1]); g_st_ms[k] = ms; tot += ms; }
        std::printf("  STAGES (last visit, x48):");
        for (int k = 0; k < kStages; ++k) std::printf(" %s %.1f", kStageNames[k], g_st_ms[k] * 48);
        std::printf(" | sum %.1f ms\n", tot * 48);
    }
    if (ok) st.pos += 1;
    return ok;
}


// ---- the T in [2..8] speculative-verify path ----
void verify_free(VerifyScratch* vs);   // exposed for ~ForwardState (model.cpp)
// One Q8_1-decode-class batched pass over all 48 visits: the projections read every dense matrix ONCE
// for all T rows (native_mmvq ncols = T), the attention is the decode split-K scorer with a row
// dimension (all T queries read the same KV pages), the experts run the active-expert tiles, and the
// rings / position / row buffers stay untouched until commit_verify_small. Eager first
// (STRATA_VERIFY_NOGRAPH=1), one HIP graph per (T, splits) once the eager path is proven.
constexpr int VCAP = 8;   // the verify scratch's row capacity (T <= 8)
constexpr int VMOE_MAX_ROUTES = 64;

struct VerifyScratch {
    int E = 0, vocab = 0, head_n_out = 0, k_used = 8, max_splits = 8;
    int last_T = 0;
    // rows
    float* buf_all = nullptr;        // [8][VCAP][E]: the walk-plan row buffers' shadows (X0 = the embeddings)
    float* in_qkv = nullptr;         // [3][VCAP][E]
    float* mix_out = nullptr;        // [VCAP][4E]
    float* msgs = nullptr;           // [VCAP][4E]
    float* mix_scratch = nullptr;    // [VCAP][MIX_SPLITS*MIX_MAXS*(1+MIX_MAXQ)]
    float *y_q = nullptr, *y_gate = nullptr, *y_k = nullptr, *y_v = nullptr, *y_rel = nullptr, *y_sink = nullptr, *dyn = nullptr;
    float *qf = nullptr, *sr = nullptr, *sink_out = nullptr, *bias_rows = nullptr;   // [VCAP][24*128]/[VCAP][384]/[VCAP][24]/[VCAP][24][1024]
    uint8_t* q8_attn = nullptr;      // [VCAP][96] Q8_1 blocks
    uint8_t* q8_dense = nullptr;     // [3][q8_bytes(E, VCAP)]
    uint8_t* q8_final = nullptr;     // [q8_bytes(E, VCAP)]
    float *resid = nullptr, *mlp_in = nullptr, *router_logits = nullptr, *final_f32 = nullptr;
    int32_t* ids = nullptr; float* weights = nullptr;   // [VCAP][8]
    float* ctrl_rank = nullptr;      // [3][VCAP][64]
    // the m4 experts' tile scratch
    kernels::Ink2VerifyMeta meta{};
    uint8_t* moe_xq8 = nullptr;      // [VCAP][q8 row bytes]
    uint8_t* moe_hq = nullptr;       // [64][hq row bytes]
    float* sorted_out = nullptr;     // [64][E]
    // outputs
    float* logits = nullptr;         // [VCAP][head_n_out]
    float* logits_pin = nullptr;     // [VCAP][head_n_out] pinned (the one-copy D2H)
    float* taps = nullptr;           // [4][VCAP][E]
    float *shadow_k = nullptr, *shadow_v = nullptr;   // [48][VCAP][1024]
    float *shadow_a = nullptr, *shadow_m = nullptr;   // [48][VCAP][E]
    // attention parts (the token-sliced [VCAP][24][max_splits](x128))
    float *parts_m = nullptr, *parts_l = nullptr, *parts_acc = nullptr;
    // pinned staging + the position cell
    float* embd_pin = nullptr;       // [VCAP][E]
    float* embd_dev = nullptr;       // [VCAP][E]
    int* pos0_pin = nullptr;
    int* pos0_dev = nullptr;
    float** bufs_dev = nullptr;       // [8] the row buffers' device pointers (the commit kernel's)
    float** bufs_pin = nullptr;       // [8] their pinned host mirror (the async upload's source)
    std::vector<cudaGraphExec_t> graphs;   // (T - 2) * 257 + splits
};

namespace {



struct VfyPtrs { const float* gain[3]; const float* forget[3]; float* out[3]; };
struct VfyNorms { const float* n[3]; };

// The wide f32 product: the decode gemv's exact operations and order per (row, token), the weight row
// read once for all T tokens.
__global__ void gemm_f32_verify_kernel(const float* __restrict__ x_rows, int T, int n_in,
                                       const float* __restrict__ w, float* __restrict__ y_rows, int n_out) {
    __shared__ float red[8][8];
    const int row = blockIdx.x;
    const float* wr = w + (size_t)row * n_in;
    float acc[8] = {};
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        const float wv = wr[i];
#pragma unroll
        for (int t = 0; t < 8; ++t) if (t < T) acc[t] = fmaf(x_rows[(size_t)t * n_in + i], wv, acc[t]);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5][t] = acc[t];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int t = 0; t < T; ++t) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) s += red[i][t];
            y_rows[(size_t)t * n_out + row] = s;
        }
    }
}

// The loop controller's fused gain/forget + blend: a warp a channel, the rank-64 dots in registers
// (gemv_batch_kernel's two-warp order: the low half's tree, the high half's tree, then the two partials
// summed), the blend per token - the gf rows never exist. The RMS scale follows in rms_scale_verify.
__global__ void __launch_bounds__(256) ctrl_blend_verify_kernel(
    const float* __restrict__ dest, int dstride, int drow,
    const float* __restrict__ msg, int mstride,
    const float* __restrict__ rank, int rank_stride,   // [n][rank_stride][64]
    VfyPtrs p, int T, int E) {
    const int j = blockIdx.y;
    const int c = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (c >= E) return;
    const int lane = threadIdx.x & 31;
    const float* g_row = p.gain[j] + (size_t)c * CTRL_RANK;
    const float* f_row = p.forget[j] + (size_t)c * CTRL_RANK;
    const float* rk = rank + (size_t)j * rank_stride * CTRL_RANK;
    for (int t = 0; t < T; ++t) {
        const float* rr = rk + (size_t)t * CTRL_RANK;
        float a0 = rr[lane] * g_row[lane], a1 = rr[lane + 32] * g_row[lane + 32];
        float b0 = rr[lane] * f_row[lane], b1 = rr[lane + 32] * f_row[lane + 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
            b0 += __shfl_xor_sync(0xffffffffu, b0, o);
            b1 += __shfl_xor_sync(0xffffffffu, b1, o);
        }
        const float y = (1.f - tanhf(b0 + b1)) * dest[(size_t)t * dstride + (size_t)j * drow + c]
                      + tanhf(a0 + a1) * msg[(size_t)t * mstride + (size_t)j * E + c];
        p.out[j][(size_t)t * E + c] = y;
    }
}

// The blended rows' RMS scale (the chunk blend's reduction, one (stream, token) row a block).
__global__ void __launch_bounds__(256) rms_scale_verify_kernel(VfyNorms nm, VfyPtrs p, int T, int E, float eps) {
    const int j = blockIdx.x, t = blockIdx.y;
    float* row = p.out[j] + (size_t)t * E;
    const float* norm = nm.n[j];
    float part = 0.f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) part = fmaf(row[c], row[c], part);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    __shared__ float warp[8], red;
    if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += warp[i];
        red = 1.0f / sqrtf(s / (float)E + eps);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < E; c += blockDim.x) row[c] = row[c] * red * norm[c];
}

// The verify loop controller: the chunk chain's wide rank launch + the fused blend + the RMS scale
// (3 launches, every grid wide for T <= 8).
bool ctrl_verify(const CtrlWeights& w, int stream0, int n_streams, const float* dest, int dstride, int drow,
                 const float* msg, int mstride, const float* rank, int rank_stride,
                 const float* const norms[3], VfyPtrs p, int T, cudaStream_t st, std::string& err) {
    const int E = w.n_embd;
    if (w.rank != CTRL_RANK) { err = "controller rank"; return false; }
    VfyPtrs bp{};
    for (int j = 0; j < CTRL_STREAMS; ++j) {
        const int sj = stream0 + (j < n_streams ? j : 0);
        bp.gain[j] = w.gain[sj]; bp.forget[j] = w.forget[sj];
        bp.out[j] = p.out[j < n_streams ? j : 0];
    }
    CtrlBatch b{};
    for (int j = 0; j < CTRL_STREAMS; ++j) {
        const int sj = stream0 + (j < n_streams ? j : 0);
        b.w[j] = w.down[sj]; b.y[j] = (float*)(rank + (size_t)j * rank_stride * CTRL_RANK);
    }
    const dim3 grid_rank(n_streams * CTRL_RANK, (unsigned)T);
    ctrl_rank_chunk_kernel<<<grid_rank, 256, 0, st>>>(dest, dstride, drow, msg, mstride, b, E, 1e-6f);
    const dim3 grid_blend((E + 7) / 8, (unsigned)n_streams);
    ctrl_blend_verify_kernel<<<grid_blend, 256, 0, st>>>(dest, dstride, drow, msg, mstride, rank, rank_stride, bp, T, E);
    VfyNorms nm{};
    for (int j = 0; j < CTRL_STREAMS; ++j) nm.n[j] = norms[j < n_streams ? j : 0];
    const dim3 grid_scale((unsigned)n_streams, (unsigned)T);
    rms_scale_verify_kernel<<<grid_scale, 256, 0, st>>>(nm, bp, T, E, 1e-6f);
    return ck(cudaGetLastError(), "verify controller launch", err);
}

// The verify post-attention conv: post_attn_rows_kernel without the ring write (the raw o rows live in
// the visit's shadow base, the pre-batch taps read the committed ring).
__global__ void __launch_bounds__(256) post_attn_verify_rows_kernel(const float* __restrict__ o_rows,
                                                                    const float* __restrict__ taps,
                                                                    const float* __restrict__ hid_rows,
                                                                    const float* __restrict__ pre_ring,
                                                                    float* __restrict__ resid_rows,
                                                                    int E, const int* __restrict__ posp,
                                                                    int pos0, int T, int boundary) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const int p0 = posp ? *posp : pos0;
    const int pos = p0 + t;
    const float x_now = o_rows[(size_t)t * E + c];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = pos - k;
        const float x = (k == 0) ? x_now
                      : (p >= p0) ? o_rows[(size_t)(t - k) * E + c]
                      : (p >= 0 ? pre_ring[(size_t)(p % 3) * E + c] : 0.f);
        acc = fmaf(taps[(size_t)c * 4 + (3 - k)], x, acc);
    }
    const float conv = (acc + x_now) * rsqrtf(5.0f);
    resid_rows[(size_t)t * E + c] = boundary ? conv : conv + hid_rows[(size_t)t * E + c];
}

// ffn_post_rows_kernel with the position from device memory and no ring write (the commit refreshes it).
__global__ void __launch_bounds__(256) ffn_post_verify_rows_kernel(const float* __restrict__ moe_rows,
                                                                   const float* __restrict__ taps,
                                                                   const float* __restrict__ resid_rows,
                                                                   const float* __restrict__ pre_ring,
                                                                   float* __restrict__ out_rows,
                                                                   const int* __restrict__ posp, int pos0,
                                                                   int T, int E) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const int p0 = posp ? *posp : pos0;
    const int pos = p0 + t;
    const float x_now = moe_rows[(size_t)t * E + c];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = pos - k;
        const float x = (k == 0) ? x_now
                      : (p >= p0) ? moe_rows[(size_t)(t - k) * E + c]
                      : (p >= 0 ? pre_ring[(size_t)(p % 3) * E + c] : 0.f);
        acc = fmaf(taps[(size_t)c * 4 + (3 - k)], x, acc);
    }
    out_rows[(size_t)t * E + c] = resid_rows[(size_t)t * E + c] + (acc + x_now) * rsqrtf(5.0f);
}

__global__ void softcap_rows_kernel(float* __restrict__ x, int stride, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float* r = x + (size_t)t * stride;
    r[i] = cap * tanhf(r[i] / cap);
}

// ONE launch for the whole commit: the visits' a/m rings and the K/V conv rings take the confirmed
// shadow rows (the last three positions' slots, each written once), the row buffers take the last
// confirmed row. blockIdx.x 0..47: the visits; 48..55: the row buffers; blockIdx.y: the columns.
__global__ void verify_commit_kernel(const float* __restrict__ shadow_k, const float* __restrict__ shadow_v,
                                     const float* __restrict__ shadow_a, const float* __restrict__ shadow_m,
                                     float* __restrict__ a_rings, float* __restrict__ m_rings,
                                     float* __restrict__ conv4_k, float* __restrict__ conv4_v,
                                     float* __restrict__ buf_all, float* const* __restrict__ bufs,
                                     int E, int pos0, int n_commit) {
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (blockIdx.x < 48) {
        const int v = blockIdx.x;
        for (int j = 0; j < 3 && j < n_commit; ++j) {
            const int t = n_commit - 1 - j, p = pos0 + t, slot = p % 3;
            if (c < E) {
                a_rings[((size_t)v * 3 + slot) * E + c] = shadow_a[((size_t)v * VCAP + t) * E + c];
                m_rings[((size_t)v * 3 + slot) * E + c] = shadow_m[((size_t)v * VCAP + t) * E + c];
            }
            if (c < 1024) {
                conv4_k[((size_t)v * 3 + slot) * 1024 + c] = shadow_k[((size_t)v * VCAP + t) * 1024 + c];
                conv4_v[((size_t)v * 3 + slot) * 1024 + c] = shadow_v[((size_t)v * VCAP + t) * 1024 + c];
            }
        }
    } else {
        const int slot = blockIdx.x - 48;
        if (c < E) bufs[slot][c] = buf_all[((size_t)slot * VCAP + n_commit - 1) * E + c];
    }
}

// the struct definition follows the section's constants (it completes model.hpp's forward declaration)

bool verify_alloc(VerifyScratch*& vs, int E, int vocab, int head_n_out, int k_used, int max_ctx, std::string& err) {
    vs = new VerifyScratch();
    std::memset(vs, 0, sizeof(*vs));
    vs->E = E; vs->vocab = vocab; vs->head_n_out = head_n_out; vs->k_used = k_used;
    vs->max_splits = decode_splits(max_ctx + VCAP);
    if (vs->max_splits > 256) vs->max_splits = 256;
    const size_t TE = (size_t)VCAP * E;
    const size_t q8e = kernels::native_q8_1_bytes(E);
    const size_t q8et = kernels::native_q8_1_bytes(E, VCAP);
    const size_t hq_row = (size_t)(1152 / 32) * 36;
    struct A { void** p; size_t bytes; const char* what; };
    const A allocs[] = {
        {(void**)&vs->buf_all, 8 * TE * 4, "verify buf shadows"},
        {(void**)&vs->in_qkv, 3 * TE * 4, "verify in qkv"},
        {(void**)&vs->mix_out, (size_t)VCAP * 4 * E * 4, "verify mix_out"},
        {(void**)&vs->msgs, (size_t)VCAP * 4 * E * 4, "verify msgs"},
        {(void**)&vs->mix_scratch, (size_t)VCAP * MIX_SPLITS * MIX_MAXS * (1 + MIX_MAXQ) * 4, "verify mix scratch"},
        {(void**)&vs->y_q, (size_t)VCAP * 3072 * 4, "verify y_q"}, {(void**)&vs->y_gate, (size_t)VCAP * 3072 * 4, "verify y_gate"},
        {(void**)&vs->y_k, (size_t)VCAP * 1024 * 4, "verify y_k"}, {(void**)&vs->y_v, (size_t)VCAP * 1024 * 4, "verify y_v"},
        {(void**)&vs->y_rel, (size_t)VCAP * 384 * 4, "verify y_rel"}, {(void**)&vs->y_sink, (size_t)VCAP * 24 * 4, "verify y_sink"},
        {(void**)&vs->dyn, (size_t)VCAP * 64 * 4, "verify dyn"},
        {(void**)&vs->qf, (size_t)VCAP * 3072 * 4, "verify qf"}, {(void**)&vs->sr, (size_t)VCAP * 384 * 4, "verify sr"},
        {(void**)&vs->sink_out, (size_t)VCAP * 24 * 4, "verify sink"},
        {(void**)&vs->bias_rows, (size_t)VCAP * 24 * 1024 * 4, "verify bias rows"},
        {(void**)&vs->q8_attn, (size_t)VCAP * 96 * 36, "verify q8 attn"},
        {(void**)&vs->q8_dense, 3 * q8et, "verify q8 dense"}, {(void**)&vs->q8_final, q8et, "verify q8 final"},
        {(void**)&vs->resid, TE * 4, "verify resid"}, {(void**)&vs->mlp_in, TE * 4, "verify mlp_in"},
        {(void**)&vs->router_logits, (size_t)VCAP * 128 * 4, "verify router logits"},
        {(void**)&vs->final_f32, TE * 4, "verify final f32"},
        {(void**)&vs->ids, (size_t)VCAP * 8 * 4, "verify ids"}, {(void**)&vs->weights, (size_t)VCAP * 8 * 4, "verify weights"},
        {(void**)&vs->ctrl_rank, 3 * (size_t)VCAP * CTRL_RANK * 4, "verify ctrl rank"},
        {(void**)&vs->meta.sorted_tok, (size_t)VMOE_MAX_ROUTES * 4, "verify meta sorted_tok"},
        {(void**)&vs->meta.sorted_e, (size_t)VMOE_MAX_ROUTES * 4, "verify meta sorted_e"},
        {(void**)&vs->meta.sorted_w, (size_t)VMOE_MAX_ROUTES * 4, "verify meta sorted_w"},
        {(void**)&vs->meta.tok_to_sorted, (size_t)VMOE_MAX_ROUTES * 4, "verify meta tok_to_sorted"},
        {(void**)&vs->meta.tile_e, (size_t)VMOE_MAX_ROUTES * 4, "verify meta tile_e"},
        {(void**)&vs->meta.tile_cnt, (size_t)VMOE_MAX_ROUTES * 4, "verify meta tile_cnt"},
        {(void**)&vs->meta.tile_row0, (size_t)VMOE_MAX_ROUTES * 4, "verify meta tile_row0"},
        {(void**)&vs->meta.tile_total, 4, "verify meta tile_total"},
        {(void**)&vs->moe_xq8, (size_t)VCAP * q8e, "verify moe xq8"},
        {(void**)&vs->moe_hq, (size_t)VMOE_MAX_ROUTES * hq_row, "verify moe hq"},
        {(void**)&vs->sorted_out, (size_t)VMOE_MAX_ROUTES * E * 4, "verify sorted out"},
        {(void**)&vs->logits, (size_t)VCAP * head_n_out * 4, "verify logits"},
        {(void**)&vs->taps, 4 * (size_t)VCAP * E * 4, "verify taps"},
        {(void**)&vs->shadow_k, (size_t)48 * VCAP * 1024 * 4, "verify shadow k"},
        {(void**)&vs->shadow_v, (size_t)48 * VCAP * 1024 * 4, "verify shadow v"},
        {(void**)&vs->shadow_a, (size_t)48 * VCAP * E * 4, "verify shadow a"},
        {(void**)&vs->shadow_m, (size_t)48 * VCAP * E * 4, "verify shadow m"},
        {(void**)&vs->parts_m, (size_t)VCAP * 24 * vs->max_splits * 4, "verify parts m"},
        {(void**)&vs->parts_l, (size_t)VCAP * 24 * vs->max_splits * 4, "verify parts l"},
        {(void**)&vs->parts_acc, (size_t)VCAP * 24 * vs->max_splits * 128 * 4, "verify parts acc"},
        {(void**)&vs->embd_dev, TE * 4, "verify embd dev"},
        {(void**)&vs->pos0_dev, 4, "verify pos dev"},
        {(void**)&vs->bufs_dev, 8 * sizeof(float*), "verify commit bufs"},
    };
    if (!ck(cudaHostAlloc(&vs->bufs_pin, 8 * sizeof(float*), cudaHostAllocDefault), "verify commit bufs pin", err)) { verify_free(vs); return false; }
    for (const auto& a : allocs)
        if (!ck(cudaMalloc(a.p, a.bytes), a.what, err)) { verify_free(vs); return false; }
    if (!ck(cudaHostAlloc(&vs->embd_pin, TE * 4, cudaHostAllocDefault), "verify embd pin", err) ||
        !ck(cudaHostAlloc(&vs->pos0_pin, 4, cudaHostAllocDefault), "verify pos pin", err) ||
        !ck(cudaHostAlloc(&vs->logits_pin, (size_t)VCAP * head_n_out * 4, cudaHostAllocDefault), "verify logits pin", err)) { verify_free(vs); return false; }
    vs->graphs.assign((size_t)(VCAP - 1) * 257, nullptr);
    return true;
}

}  // namespace

// exposed for ~ForwardState (model.cpp)
void verify_free(VerifyScratch* vs) {
    if (!vs) return;
    for (cudaGraphExec_t g : vs->graphs) if (g) cudaGraphExecDestroy(g);
    cudaFree(vs->buf_all); cudaFree(vs->in_qkv); cudaFree(vs->mix_out); cudaFree(vs->msgs);
    cudaFree(vs->mix_scratch); cudaFree(vs->y_q); cudaFree(vs->y_gate); cudaFree(vs->y_k); cudaFree(vs->y_v);
    cudaFree(vs->y_rel); cudaFree(vs->y_sink); cudaFree(vs->dyn); cudaFree(vs->qf); cudaFree(vs->sr);
    cudaFree(vs->sink_out); cudaFree(vs->bias_rows); cudaFree(vs->q8_attn); cudaFree(vs->q8_dense);
    cudaFree(vs->q8_final); cudaFree(vs->resid); cudaFree(vs->mlp_in); cudaFree(vs->router_logits);
    cudaFree(vs->ids); cudaFree(vs->weights); cudaFree(vs->ctrl_rank);
    cudaFree(vs->meta.sorted_tok); cudaFree(vs->meta.sorted_e); cudaFree(vs->meta.sorted_w);
    cudaFree(vs->meta.tok_to_sorted); cudaFree(vs->meta.tile_e); cudaFree(vs->meta.tile_cnt);
    cudaFree(vs->meta.tile_row0); cudaFree(vs->meta.tile_total);
    cudaFree(vs->moe_xq8); cudaFree(vs->moe_hq); cudaFree(vs->sorted_out);
    cudaFree(vs->logits); cudaFree(vs->taps);
    cudaFree(vs->shadow_k); cudaFree(vs->shadow_v); cudaFree(vs->shadow_a); cudaFree(vs->shadow_m);
    cudaFree(vs->parts_m); cudaFree(vs->parts_l); cudaFree(vs->parts_acc);
    cudaFree(vs->embd_dev); cudaFree(vs->pos0_dev); cudaFree(vs->bufs_dev);
    cudaFreeHost(vs->embd_pin); cudaFreeHost(vs->pos0_pin); cudaFreeHost(vs->bufs_pin);
    cudaFreeHost(vs->logits_pin);
    delete vs;
}

namespace {

// The projections: every quantized matrix once for all T rows (native_mmvq ncols = T), the f32 rows
// (sink, the full layers' dynamic taps) through the wide gemm.
bool verify_project(const DenseAttnWeights& aw, const float* xq, const float* xk, const float* xv,
                    int T, float* y_q, float* y_k, float* y_v, float* y_rel, float* y_gate, float* y_sink,
                    float* dyn_k, float* dyn_v, uint8_t* q8_dense, cudaStream_t s, std::string& err) {
    const int E = aw.n_embd;
    const size_t qb = forward_q8_bytes(E, T);
    kernels::native_quantize_q8_1(xq, q8_dense, E, T, s);
    const uint8_t* q8k = q8_dense, *q8v = q8_dense;
    const bool shared = (xk == xq) && (xv == xq);
    if (!shared) {
        if (xk != xq) { q8k = q8_dense + qb; kernels::native_quantize_q8_1(xk, (void*)q8k, E, T, s); }
        if (xv != xq && xv != xk) { q8v = q8_dense + 2 * qb; kernels::native_quantize_q8_1(xv, (void*)q8v, E, T, s); }
        else if (xv == xk) q8v = q8k;
    }
    struct O { const QuantW* w; const uint8_t* x8; const float* x; float* y; };
    const O outs[] = {
        {&aw.proj_q, q8_dense, xq, y_q}, {&aw.proj_k, q8k, xk, y_k}, {&aw.proj_v, q8v, xv, y_v},
        {&aw.proj_rel, q8_dense, xq, y_rel}, {&aw.proj_gate, q8_dense, xq, y_gate},
    };
    for (const auto& o : outs) {
        if (o.w->type == 0) gemm_f32_verify_kernel<<<o.w->n_out, 256, 0, s>>>(o.x, T, E, (const float*)o.w->data, o.y, o.w->n_out);
        else kernels::native_mmvq(o.w->type, o.w->data, o.x8, o.y, E, o.w->n_out, T, s);
    }
    gemm_f32_verify_kernel<<<24, 256, 0, s>>>(xq, T, E, (const float*)aw.proj_sink.data, y_sink, 24);
    if (dyn_k && dyn_v) {
        gemm_f32_verify_kernel<<<32, 256, 0, s>>>(xk, T, E, (const float*)aw.proj_k_conv.data, dyn_k, 32);
        gemm_f32_verify_kernel<<<32, 256, 0, s>>>(xv, T, E, (const float*)aw.proj_v_conv.data, dyn_v, 32);
    }
    return ck(cudaGetLastError(), "verify projections", err);
}

// One verify pass's 48 visits + the output head. posp: the position from *posp (a captured graph);
// null: pos0_host. The rings, the row buffers and st.pos are untouched.
bool verify_body(const Inkling2Model& m, ForwardState& st, VerifyScratch& vs, int T, const int* posp,
                 int pos0_host, cudaStream_t s, std::string& err) {
    const Geometry& g = m.pack().geo();
    const int E = g.n_embd, K = g.n_used;
    const int TE = VCAP * E;
    Session& sess = st.sess;
    static thread_local std::vector<VisitStep> plan;
    static thread_local const Geometry* plan_geo = nullptr;
    if (plan_geo != &g) { plan = walk_plan(g); plan_geo = &g; }
    static const bool moe_fallback = [] {
        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VERIFY_MOE_FALLBACK", "STRATA_INKLING_VERIFY_MOE_FALLBACK");
        return e && e[0] == '1';
    }();
#define VFAIL(what) do { if (!ck(cudaGetLastError(), what, err)) return false; } while (0)
    if (posp && !ck(cudaMemcpyAsync(vs.pos0_dev, vs.pos0_pin, sizeof(int), cudaMemcpyHostToDevice, s), "verify pos", err)) return false;
    // 0) the embeddings (the pinned rows are the caller's) and their norm into X0's shadow
    if (!ck(cudaMemcpyAsync(vs.embd_dev, vs.embd_pin, (size_t)T * E * 4, cudaMemcpyHostToDevice, s), "verify embd up", err)) return false;
    {
        const PostAttnWeights& w0 = m.layer(0).post;
        rms_norm_kernel<<<T, 256, 0, s>>>(vs.embd_dev, w0.embd_norm, vs.buf_all, nullptr, E, w0.rms_eps);
        VFAIL("verify embd norm");
    }
    // STRATA_VSM_STAGEMS=1 (eager only): the verify body's per-visit stage times, summed over the walk
    // STRATA_VSM_STAGEMS=1 (eager only): per-stage host timing - every stage boundary drains the
    // stream, so the absolute total is inflated; the breakdown is the point.
    // STRATA_VSM_EV=1 (eager only): the per-stage hipEvent pairs (no syncs between stages)
    // STRATA_VSM_EV=1 (eager only): the UNSYNCED per-(visit, stage) hipEvent profile - one event
    // pair per (visit, stage), recorded per visit, read ONCE after the final sync. No mid-walk
    // syncs, no inflation. 48 visits x 8 stages x 2 = 768 events, created once on the first call.
    static int stagems = (INKLING2MINI_GETENV("STRATA_INKLING2MINI_VSM_EV", "STRATA_VSM_EV") != nullptr && !posp) ? 1 : 0;
    static cudaEvent_t sev[48][2][8];
    static bool sev_ready = false;
    static float st_ms[8] = {};
    if (stagems && !sev_ready) {
        for (int v = 0; v < 48; ++v) for (int k = 0; k < 8; ++k) { cudaEventCreate(&sev[v][0][k]); cudaEventCreate(&sev[v][1][k]); }
        sev_ready = true;
    }
    auto stage_mark_v = [&](int vv, int k) {
        if (!stagems) return;
        cudaEventRecord(sev[vv][1][(k + 7) % 8], s);   // the previous stage's end == this boundary
        cudaEventRecord(sev[vv][0][k], s);             // this stage's start
    };
    // 1) the 48 visits
    for (const VisitStep& step : plan) {
        const int v = step.visit, l = step.layer;
        const LayerWeights& lw = m.layer(l);
        const DenseAttnWeights& aw = lw.attn;
        const PostAttnWeights& pw = lw.post;
        const bool full = lw.full;
        const bool boundary = (l % 6 == 0);
        float* const hid_buf = vs.buf_all + (size_t)step.hid_buf * TE;
        float* const out_buf = vs.buf_all + (size_t)step.out_buf * TE;
        float* const in_q = vs.in_qkv, *in_k = vs.in_qkv + TE, *in_v = vs.in_qkv + 2 * TE;
        float* in_k_p = in_k, *in_v_p = in_v;   // the shared-input path points these at in_q
        // ---- the attention's inputs (the chunk path's batched mix/norm forms) ----
        {
            const float* norms[3] = {aw.norm_q, aw.norm_k, aw.norm_v};
            if (aw.n_res_q == 0) {
                const float* wq[3] = {aw.norm_q, aw.norm_q, aw.norm_q};
                forward_norm_rows_chunk(hid_buf, E, 0, in_q, E, TE, wq, 1, T, E, aw.rms_eps, s);
                in_k_p = in_v_p = in_q;   // the same normed row feeds q/k/v (one quantize, shared activations)
            } else {
                int slots[8];
                for (int i = 0; i < step.n_blocks; ++i) slots[i] = step.blocks[i];
                slots[step.n_blocks] = -1;
                if (!forward_mix_chunk(vs.buf_all, TE, hid_buf, nullptr, slots, step.n_blocks + 1,
                                       aw.res_query, aw.n_res_q, vs.mix_scratch, vs.mix_out, T, E, s)) { err = std::string("verify mix: ") + cudaGetErrorString(cudaGetLastError()); return false; }
                if (!step.msgs) {
                    if (full) {
                        forward_norm_rows_chunk(vs.mix_out, 4 * E, E, in_q, E, TE, norms, 3, T, E, aw.rms_eps, s);
                    } else {
                        const float* wq[3] = {aw.norm_q, aw.norm_q, aw.norm_q};
                        forward_norm_rows_chunk(vs.mix_out, 4 * E, 0, in_q, E, TE, wq, 1, T, E, aw.rms_eps, s);
                        in_k_p = in_v_p = in_q;
                    }
                } else {
                    const int bslots[2] = {step.bank[0], step.bank[1]};
                                if (!forward_mix_chunk(vs.buf_all, TE, nullptr, nullptr, bslots, 2, m.msg_query(l, 0), 4,
                                           vs.mix_scratch, vs.msgs, T, E, s)) { err = std::string("verify msg mix: ") + cudaGetErrorString(cudaGetLastError()); return false; }
                                VfyPtrs vp{};
                    vp.out[0] = in_q; vp.out[1] = in_k; vp.out[2] = in_v;
                    if (!ctrl_verify(lw.ctrl, 0, 3, vs.mix_out, 4 * E, full ? E : 0, vs.msgs, 4 * E,
                                     vs.ctrl_rank, VCAP, norms, vp, T, s, err)) return false;
                }
            }
            VFAIL("verify inputs");
        }
        stage_mark_v(v, 1);
        // ---- the projections: every matrix once for all T rows ----
        {
            float* dyn_k = full ? vs.dyn : nullptr;
            float* dyn_v = full ? vs.dyn + (size_t)VCAP * 32 : nullptr;
            if (!verify_project(aw, in_q, in_k_p, in_v_p, T, vs.y_q, vs.y_k, vs.y_v, vs.y_rel, vs.y_gate,
                                vs.y_sink, dyn_k, dyn_v, vs.q8_dense, s, err)) return false;
        }
        stage_mark_v(v, 2);
        // ---- the PREP: pages + the rows' shadow K/V (the rings stay read-only) ----
        strata::kernels::inkling2_attn_prep_verify(vs.y_q, vs.y_k, vs.y_v, vs.y_rel, vs.y_sink,
                                                   aw.taps_k, aw.taps_v, full ? vs.dyn : nullptr,
                                                   full ? vs.dyn + (size_t)VCAP * 32 : nullptr,
                                                   aw.q_clip, aw.rel_clip,
                                                   sess.visit_conv_ring_k(v), sess.visit_conv_ring_v(v),
                                                   vs.shadow_k + (size_t)v * VCAP * 1024,
                                                   vs.shadow_v + (size_t)v * VCAP * 1024,
                                                   sess.writable_table(v), pos0_host, !full,
                                                   vs.qf, vs.sr, vs.sink_out,
                                                   g.qk_clip, g.rel_clip, g.log_alpha, g.log_floor,
                                                   T, posp, s);
        VFAIL("verify prep");
        // ---- the attention: the decode split-K scorer over the batch, the fused-Q8 final reduce ----
        const int splits = decode_splits(pos0_host + T, g.n_head);
        const int v_splits = full ? splits : std::min(splits, 16);
        strata::kernels::inkling2_attn_verify_rows(vs.qf, m.rel_table(l), vs.sr, vs.sink_out, vs.y_gate,
                                                   sess.writable_table(v), vs.q8_attn, vs.bias_rows,
                                                   vs.parts_m, vs.parts_l, vs.parts_acc,
                                                   pos0_host, !full, v_splits, T, posp, s);
        VFAIL("verify attention");
        stage_mark_v(v, 3);
        // ---- post-attention: the o projection once for all rows (the raw o rows land in shadow_a),
        // the residual conv (pre-batch taps read the committed ring), the boundary residual ----
        {
            float* shadow_a = vs.shadow_a + (size_t)v * VCAP * E;
            // one weight read for all T rows (native_mmvq, ncols = T <= 8, the same Q8_1 class)
            kernels::native_mmvq(pw.proj_out.type, pw.proj_out.data, vs.q8_attn, shadow_a, 3072, E, T, s);
            post_attn_verify_rows_kernel<<<dim3((E + 255) / 256, (unsigned)T), 256, 0, s>>>(
                shadow_a, pw.taps_post, hid_buf, st.a_rings + (size_t)v * 3 * E, vs.resid,
                E, posp, pos0_host, T, boundary ? 1 : 0);
            VFAIL("verify post attn");
        }
        stage_mark_v(v, 4);
        // ---- the MLP input: [blocks (with the hid at a boundary)..., resid] -> mix -> (ctrl | norm) ----
        {
            int slots2[8];
            int n2 = 0;
            for (int i = 0; i < step.n_blocks; ++i) slots2[n2++] = step.blocks[i];
            if (boundary) slots2[n2++] = -1;
            slots2[n2++] = -2;
            if (!forward_mix_chunk(vs.buf_all, TE, hid_buf, vs.resid, slots2, n2, pw.ffn_res_query, 1,
                                   vs.mix_scratch, vs.mix_out, T, E, s)) { err = "verify ffn mix"; return false; }
            if (step.msgs) {
                VfyPtrs vp{};
                vp.out[0] = vs.mlp_in;
                const float* fnorms[3] = {pw.ffn_norm, pw.ffn_norm, pw.ffn_norm};
                if (!ctrl_verify(lw.ctrl, 3, 1, vs.mix_out, 4 * E, 0, vs.msgs + 3 * (size_t)E, 4 * E,
                                 vs.ctrl_rank, VCAP, fnorms, vp, T, s, err)) return false;
            } else {
                const float* wf[3] = {pw.ffn_norm, pw.ffn_norm, pw.ffn_norm};
                forward_norm_rows_chunk(vs.mix_out, 4 * E, 0, vs.mlp_in, E, 0, wf, 1, T, E, pw.rms_eps, s);
            }
            VFAIL("verify mlp in");
        }
        stage_mark_v(v, 5);
        // ---- the router: the wide logits gemm + the chunk select ----
        gemm_f32_verify_kernel<<<lw.router.n_expert, 256, 0, s>>>(vs.mlp_in, T, E, lw.router.w, vs.router_logits, lw.router.n_expert);
        // the decode's exact select: T launches of the single-token kernel (bisect showed the chunk
        // select's tail ranks differ on the same scores; identical per-row math)
        for (int t = 0; t < T; ++t)
            router_select_kernel<<<1, lw.router.n_expert, 0, s>>>(vs.router_logits + (size_t)t * lw.router.n_expert,
                                                                  lw.router.bias, lw.router.n_expert, K, lw.router.expert_scale,
                                                                  vs.ids + (size_t)t * K, vs.weights + (size_t)t * K);
        VFAIL("verify router");
        if (const char* vv = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VSM_V", "STRATA_VSM_V"); vv && atoi(vv) == v) {   // the verify bisect
            float lg[128], mi[3], w8[8]; int32_t id8[8];
            cudaMemcpyAsync(lg, vs.router_logits, 512, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(mi, vs.mlp_in, 12, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(w8, vs.weights, 32, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(id8, vs.ids, 32, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            double sm = 0; for (int i = 0; i < 128; ++i) sm += lg[i];
            std::printf("    [vrfy v%d] mlp %.7f %.7f %.7f | rlog %.7f %.7f %.7f | sum128 %.7f | ids %d %d %d %d %d %d %d %d | w %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f\n",
                        v, mi[0], mi[1], mi[2], lg[0], lg[1], lg[2], sm, id8[0], id8[1], id8[2], id8[3], id8[4], id8[5], id8[6], id8[7],
                        w8[0], w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7]);
        }
        stage_mark_v(v, 6);
        // ---- the experts: the active-expert tiles, the outputs into the visit's shadow_m ----
        {
            float* shadow_m = vs.shadow_m + (size_t)v * VCAP * E;
            if (moe_fallback) {
                for (int t = 0; t < T; ++t)
                    if (!forward_moe(m.experts(l), vs.mlp_in + (size_t)t * E, vs.ids + (size_t)t * K,
                                     vs.weights + (size_t)t * K, K, shadow_m + (size_t)t * E, st.moe, s, err)) return false;
            } else {
                const ResidentExperts& ex = m.experts(l);
                const size_t x_row = kernels::native_q8_1_bytes(E);
                const size_t hq_row = (size_t)(NFF / 32) * 36;
                kernels::ink2_verify_moe_pack(vs.ids, vs.weights, T * K, K, vs.meta, s);
                kernels::native_quantize_q8_1(vs.mlp_in, vs.moe_xq8, E, T, s);
                kernels::ink2_verify_moe_gu_tiled(ex.gu_type, ex.geo, vs.meta, vs.moe_xq8, x_row, vs.moe_hq, hq_row, E, NFF, T * K, s);
                kernels::ink2_verify_moe_down_tiled(ex.d_type, ex.geo, vs.meta, vs.moe_hq, hq_row, vs.sorted_out, E, NFF, T * K, s);
                kernels::ink2_verify_moe_combine(vs.meta, ex.tails_dev, vs.sorted_out, shadow_m, T, K, E, s);
                VFAIL("verify moe");
            }
        }
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_VSM_MOECHK", "STRATA_VSM_MOECHK")) {   // m4 vs the decode's per-row experts, bit-for-bit
            float* const shadow_m = vs.shadow_m + (size_t)v * VCAP * E;
            float* chk = vs.sorted_out;   // reuse as [T][E] scratch
            for (int t = 0; t < T; ++t)
                if (!forward_moe(m.experts(l), vs.mlp_in + (size_t)t * E, vs.ids + (size_t)t * K,
                                 vs.weights + (size_t)t * K, K, chk + (size_t)t * E, st.moe, s, err)) return false;
            double mx = 0; int nan = 0;
            static std::vector<float> a, b;
            a.resize((size_t)T * E); b.resize((size_t)T * E);
            cudaMemcpyAsync(a.data(), shadow_m, a.size() * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(b.data(), chk, b.size() * 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::isnan(a[i]) || std::isnan(b[i])) ++nan;
                double d = std::fabs((double) a[i] - b[i]);
                if (d > mx) mx = d;
            }
            std::printf("    [moechk] v%d L%d gu %d d %d: max|m4-fallback| %.7g nan %d\n", v, l,
                        m.experts(l).gu_type, m.experts(l).d_type, mx, nan);
        }
        stage_mark_v(v, 7);
        // ---- the expert output's residual conv -> the visit's out_buf shadow ----
        ffn_post_verify_rows_kernel<<<dim3((E + 255) / 256, (unsigned)T), 256, 0, s>>>(
            vs.shadow_m + (size_t)v * VCAP * E, pw.taps_ffn_post, vs.resid,
            st.m_rings + (size_t)v * 3 * E, out_buf, posp, pos0_host, T, E);
        VFAIL("verify ffn post");
        // ---- the DFlash2 taps: the post-residual visits' out_buf rows (the commit hands them over) ----
        if (v == 5 || v == 23 || v == 41) {
            const int slot = v == 5 ? 0 : v == 23 ? 1 : 2;
            if (!ck(cudaMemcpyAsync(vs.taps + (size_t)slot * VCAP * E, out_buf, (size_t)T * E * 4,
                                    cudaMemcpyDeviceToDevice, s), "verify tap", err)) return false;
        }
        stage_mark_v(v, 0);   // wraps back to the next visit's inputs (also absorbs the report's own time)
    }
    // 2) the output stage for every row: the final mix, the norm, the head, the softcap
    {
        const VisitStep& last = plan.back();
        int slots[8];
        int n = 0;
        for (int i = 0; i < last.n_blocks; ++i) slots[n++] = last.blocks[i];
        slots[n++] = last.out_buf;
        if (!forward_mix_chunk(vs.buf_all, TE, nullptr, nullptr, slots, n, m.output_res_query(), 1,
                               vs.mix_scratch, vs.mix_out, T, E, s)) { err = "verify output mix"; return false; }
        const float* wf[3] = {m.output_norm(), m.output_norm(), m.output_norm()};
        forward_norm_rows_chunk(vs.mix_out, 4 * E, 0, vs.final_f32, E, 0, wf, 1, T, E, g.rms_eps, s);
        if (!ck(cudaMemcpyAsync(vs.taps + 3 * (size_t)VCAP * E, vs.final_f32, (size_t)T * E * 4,
                                cudaMemcpyDeviceToDevice, s), "verify tap 3", err)) return false;
        if (const char* vv = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VSM_V", "STRATA_VSM_V"); vv && atoi(vv) == 47) {
            float f[8];
            cudaMemcpyAsync(f, vs.final_f32, 16, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(f + 4, vs.final_f32 + E, 16, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            std::printf("    [vrfy fin] %.7f %.7f %.7f %.7f | row1 %.7f %.7f %.7f %.7f\n", f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
        }
        kernels::native_quantize_q8_1(vs.final_f32, vs.q8_final, E, T, s);
        // one weight read for all T rows (native_mmvq, ncols = T <= 8)
        kernels::native_mmvq(m.head().type, m.head().data, vs.q8_final, vs.logits, E, m.head().n_out, T, s);
        const int V = g.n_vocab;
        softcap_rows_kernel<<<dim3((unsigned)((V + 255) / 256), (unsigned)T), 256, 0, s>>>(vs.logits, m.head().n_out, V, 30.0f);
        VFAIL("verify head");
    }
    if (stagems) {
        cudaEventRecord(sev[47][1][7], s);
        cudaEventSynchronize(sev[47][1][7]);
        static const char* names[8] = {"inputs", "project", "prep+attn", "post+oproj", "mlp-in", "router", "experts", "ffn-post"};
        float tot = 0;
        for (int k = 0; k < 8; ++k) {
            for (int v = 0; v < 48; ++v) {
                float ms = 0;
                cudaEventElapsedTime(&ms, sev[v][0][k], sev[v][1][k]);
                st_ms[k] += ms;
            }
            tot += st_ms[k];
        }
        std::fprintf(stderr, "    [evstages]");
        for (int k = 0; k < 8; ++k) std::fprintf(stderr, " %s %.2f", names[k], st_ms[k]);
        std::fprintf(stderr, " | sum %.2f ms\n", tot);
        stagems = 0;   // the profile is one snapshot: the event reads destabilize later walks
    }
#undef VFAIL
    return true;
}

}  // namespace

bool forward_verify_small(const Inkling2Model& m, ForwardState& st, const int* tokens, int T,
                          float* logits_out, void* stream_, std::string& err) {
    const Geometry& g = m.pack().geo();
    if (T < 2 || T > VCAP) { err = "verify T out of [2..8]"; return false; }
    cudaStream_t s = stream_ ? (cudaStream_t)stream_ : explicit_stream(nullptr);
    if (!st.verify) {
        if (!ck(cudaStreamSynchronize(s), "verify alloc sync", err)) return false;
        if (!verify_alloc(st.verify, g.n_embd, g.n_vocab, m.head().n_out, g.n_used, st.sess.cfg().max_ctx, err)) return false;
    }
    VerifyScratch& vs = *st.verify;
    for (int t = 0; t < T; ++t)
        if (!m.pack().embedding_row_f32(tokens[t], vs.embd_pin + (size_t)t * g.n_embd, err)) return false;
    const int splits = decode_splits(st.pos + T, g.n_head);
    static const bool nograph = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VERIFY_NOGRAPH", "STRATA_VERIFY_NOGRAPH") != nullptr;
    cudaGraphExec_t& ge = vs.graphs[(size_t)(T - 2) * 257 + (size_t)std::min(splits, 256)];
    if (!nograph && !ge) {
        if (!ck(cudaStreamSynchronize(s), "verify capture sync", err)) return false;
        *vs.pos0_pin = st.pos;
        forward_set_capturing(true);
        const bool started = ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "verify capture begin", err);
        bool body = false;
        if (started) body = verify_body(m, st, vs, T, vs.pos0_dev, st.pos, s, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(s, &graph);
        forward_set_capturing(false);
        if (!started || !body || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (err.empty()) err = std::string("verify capture: ") + cudaGetErrorString(ce);
            return false;
        }
        const cudaError_t ie = cudaGraphInstantiate(&ge, graph, 0);
        cudaGraphDestroy(graph);
        if (!ck(ie, "verify graph instantiate", err)) return false;
    }
    bool ok = true;
    if (nograph) {
        ok = verify_body(m, st, vs, T, nullptr, st.pos, s, err);
    } else {
        *vs.pos0_pin = st.pos;
        ok = ck(cudaGraphLaunch(ge, s), "verify graph launch", err);
    }
    vs.last_T = T;
    if (ok) ok = ck(cudaMemcpyAsync(vs.logits_pin, vs.logits, (size_t)T * m.head().n_out * 4,
                                    cudaMemcpyDeviceToHost, s), "verify logits", err);
    if (ok) ok = ck(cudaStreamSynchronize(s), "verify sync", err);
    if (ok)
        for (int t = 0; t < T; ++t)
            std::memcpy(logits_out + (size_t)t * g.n_vocab, vs.logits_pin + (size_t)t * m.head().n_out,
                        (size_t)g.n_vocab * 4);
    return ok;
}

bool commit_verify_small(ForwardState& st, int n_accept, const float** taps_dev_out, void* stream_, std::string& err) {
    if (!st.verify) { err = "commit before a verify"; return false; }
    VerifyScratch& vs = *st.verify;
    cudaStream_t s = stream_ ? (cudaStream_t)stream_ : explicit_stream(nullptr);
    const int E = vs.E;
    const int n_commit = std::min(n_accept + 1, vs.last_T > 0 ? vs.last_T : n_accept + 1);
    if (n_commit < 1) { err = "commit rows"; return false; }
    {
        // the row buffers' pointers never change after init(): the pinned mirror is filled once
        static bool bufs_filled = false;
        if (!bufs_filled) {
            for (int i = 0; i < 8; ++i) vs.bufs_pin[i] = st.buf[i];
            bufs_filled = true;
        }
        if (!ck(cudaMemcpyAsync(vs.bufs_dev, vs.bufs_pin, 8 * sizeof(float*), cudaMemcpyHostToDevice, s), "commit bufs up", err)) return false;
        // grid (56 visits+buffers, 9 column blocks): c covers E (2304) and the 1024-wide conv rings
        verify_commit_kernel<<<dim3(8 + 48, (unsigned)((E + 255) / 256)), 256, 0, s>>>(
            vs.shadow_k, vs.shadow_v, vs.shadow_a, vs.shadow_m,
            st.a_rings, st.m_rings, st.sess.conv4_k(), st.sess.conv4_v(),
            vs.buf_all, (float* const*)vs.bufs_dev, E, st.pos, n_commit);
        if (!ck(cudaGetLastError(), "commit launch", err)) return false;
    }
    st.pos += n_commit;
    if (taps_dev_out) *taps_dev_out = vs.taps;
    return true;
}

}  // namespace strata::inkling2
