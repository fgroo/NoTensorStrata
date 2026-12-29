// src/inkling2mini/walk.cpp - M2e standalone driver: load a pack, validate the inventory, run the
// session smoke (one synthetic decode token through the real session wiring: conv4 rings, kv
// write, batched 48-visit decode). The full 24-layer forward lands here incrementally
// (forward.cpp); this file stays the CLI entry.
//
//   inkling2mini_walk <pack-dir> [--inventory-only]
#include "strata/inkling2/pack.hpp"
#include "inkling2mini_env.hpp"
#include "strata/inkling2/forward.hpp"
#include "strata/inkling2/model.hpp"
#include "strata/inkling2/moe.hpp"
#include "gold.hpp"
#include "ggml.h"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/inkling2/forward.hpp"
#include "strata/inkling2/model.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/inkling2/session.hpp"
#include <hip/hip_runtime.h>
#include "strata/inkling2/dspark.hpp"
#include "strata/inkling2/dspark_kernels.hpp"
#include "strata/inkling2/dflash2.hpp"
#include "strata/kernels/inkling2_attn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
uint16_t f16_bits(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
float f32_from_f16_bits(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }
__global__ void softcap30(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 30.0f * tanhf(x[i] / 30.0f);
}

float f16_round(float f) { return f32_from_f16_bits(f16_bits(f)); }

// a dense.bin tensor as F32 on the host: Pack::dense_f32, i.e. ggml's own to_float for the
// quantized projections (the reference), a copy for the F32 norms/taps. The golds read every
// weight through this - the raw bytes are Q4_K..Q8_0/IQ3_XXS/BF16, not floats.
std::vector<float> f32_of(const strata::inkling2::Pack& pack, const std::string& name) {
    std::vector<float> v;
    std::string e;
    const strata::inkling2::TensorRef* t = pack.find(name);
    if (!t) e = "missing"; else if (!pack.dense_f32(*t, v, e)) {}
    if (!e.empty()) { std::fprintf(stderr, "%s: %s\n", name.c_str(), e.c_str()); exit(2); }
    return v;
}
// the same, uploaded to the device as F32
float* upload_f32_of(const strata::inkling2::Pack& pack, const std::string& name) {
    std::vector<float> v = f32_of(pack, name);
    float* d; cudaMalloc(&d, v.size() * 4); cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    return d;
}
// the dense path's input as the kernels see it: ggml's Q8_1 reference quantization (fp16 block scale,
// int8 codes), back to floats - what native_mmvq multiplies the exact weight codes with
std::vector<double> q81(const std::vector<double>& x) {
    // native_quantize_q8_1's arithmetic (native_mmvq.cu): d = amax/127 in fp32, q = roundf(x/d),
    // the stored scale fp16(d) - so ties fall where the kernel's do
    std::vector<double> out(x.size());
    for (size_t blk = 0; blk < x.size() / 32; ++blk) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs((float)x[blk * 32 + j]));
        const float d = amax / 127.0f;
        const float d16 = f32_from_f16_bits(f16_bits(d));
        for (int j = 0; j < 32; ++j) {
            const float xi = (float)x[blk * 32 + j];
            const float q = amax == 0.f ? 0.f : std::round(xi / d);
            out[blk * 32 + j] = (double)d16 * (double)(int8_t)std::min(127.f, std::max(-127.f, q));
        }
    }
    return out;
}

// two Q8_0 words with their fp16 scales as the kernels and the golds quantize them: 0 = equal,
// 1 = rounding (the scales within one fp16 step and every code within one step: the fp32 sums
// behind the scales accumulate in different orders, and a block maximum on an fp16 tie flips
// its scale and the codes with it), 2 = a real difference
int q8_word_cmp(uint32_t a, uint32_t b, uint16_t da, uint16_t db) {
    if (a == b && da == db) return 0;
    const int ma = da & 0x7fff, mb = db & 0x7fff;
    if (std::abs(ma - mb) > 1) return 2;
    for (int i = 0; i < 4; ++i)
        if (std::abs((int8_t)(a >> (8 * i)) - (int8_t)(b >> (8 * i))) > 1) return 2;
    return 1;
}
}  // namespace

namespace strata::inkling2 { int chain_gold_test(const Pack& pack, const char* dump_path, int token); int chain_gold_prompt_test(const Pack& pack, const char* ref_path, int positions); }

namespace {

int inventory_only(const strata::inkling2::Pack& pack) {
    const auto& g = pack.geo();
    std::printf("geometry: %d layers, loop %d..%d x%d passes, %d visits, embd %d, vocab %d, ff %d\n",
                g.n_layers, g.loop_start, g.loop_end, g.loop_passes, g.n_visits(), g.n_embd, g.n_vocab, g.n_ff);
    std::printf("heads %d:%d:%d, window %d, rel rows %d, experts %d (used %d)\n",
                g.n_head, g.n_head_kv, g.head_dim, g.window, g.rel_rows, g.n_expert, g.n_used);
    int n_full = 0;
    for (int v = 0; v < g.n_visits(); ++v) n_full += k::inkling2_visit_is_full(v);
    std::printf("visit classification: %d full + %d SWA (kernel rule)\n", n_full, g.n_visits() - n_full);
    // the tensors every layer needs, per the basalt blueprint
    // common core every layer carries; the full-attention layers (5/11/17/23) additionally have
    // per-projection input norms and conv projections instead of attn_norm (the pack census
    // confirmed the split), layer 0 has no attn_res_query
    static const char* core_req[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
        "attn_q_clip.weight", "attn_rel.weight", "attn_rel_bias.weight", "attn_rel_clip.weight",
        "attn_sink_proj.weight", "attn_post_conv.weight", "attn_k_conv.weight", "attn_v_conv.weight",
        "ffn_norm.weight", "ffn_gate_inp.weight", "ffn_post_conv.weight", "ffn_res_query.weight",
    };
    static const char* loop_req[] = {"attn_norm.weight", "attn_res_query.weight"};
    static const char* full_req[] = {
        "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
        "attn_k_conv_proj.weight", "attn_v_conv_proj.weight", "attn_res_query.weight",
    };
    static const char* global_[] = {
        "token_embd.weight", "token_embd_norm.weight", "output.weight", "output_norm.weight",
        "output_res_query.weight", "loop_kv_res_query.weight", "loop_res_query.weight",
    };
    int missing = 0;
    for (const char* base : global_) {
        if (!pack.find(base)) { std::printf("  MISSING global %s\n", base); ++missing; }
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const bool full_layer = (l % 6 == 5);
        auto need = [&](const char* suf) {
            const std::string name = "blk." + std::to_string(l) + "." + suf;
            if (!pack.find(name)) { std::printf("  MISSING %s\n", name.c_str()); ++missing; }
        };
        for (const char* suf : core_req) need(suf);
        if (full_layer) { for (const char* suf : full_req) need(suf); }
        else if (l != 0) { for (const char* suf : loop_req) need(suf); }
    }
    std::printf("inventory: %zu tensors in index, %d missing (core+type-specific expectations)\n",
                pack.tensor_count(), missing);
    // spot-check two shapes from the real pack
    if (const auto* t = pack.find("blk.0.attn_rel_bias.weight"))
        std::printf("  blk.0.attn_rel_bias.weight: ne = [%llu, %llu] (%llu B) - expect [16, 1024]\n",
                    (unsigned long long)t->ne[0], (unsigned long long)(t->ne.size() > 1 ? t->ne[1] : 0),
                    (unsigned long long)t->dst_bytes);
    if (const auto* t = pack.find("blk.0.attn_q_clip.weight"))
        std::printf("  blk.0.attn_q_clip.weight: ne = [%llu, %llu] (%llu B) - expect [128, 24]\n",
                    (unsigned long long)t->ne[0], (unsigned long long)(t->ne.size() > 1 ? t->ne[1] : 0),
                    (unsigned long long)t->dst_bytes);
    return missing == 0 ? 0 : 1;
}

int session_smoke(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    const auto& g = pack.geo();
    SessionConfig cfg;
    cfg.max_ctx = 1 << 14;      // 16K: full visits get 257 pages each
    Session sess;
    std::string err;
    if (!sess.init(cfg, err)) { std::fprintf(stderr, "session init: %s\n", err.c_str()); return 2; }
    std::printf("session: %d full pages/visit, tables + rings + scratch allocated\n", sess.max_full_pages());

    // synthetic inputs for ONE decode token (real forward fills these from the projections)
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int V = k::INK2_VISITS;
    std::vector<float> vq((size_t)V * 24 * 128, 0.03f), vsr((size_t)V * 24 * 16);
    std::vector<float> vsink((size_t)V * 24, 0.f);
    std::vector<uint16_t> vrel((size_t)V * 16 * 1024, 0x3800), vgate((size_t)V * 24 * 128, 0x3800);
    for (auto& v : vsr) v = 0.1f;
    float *dvq, *dvsr, *dvsink, *dkc, *dvc;
    uint16_t *dvrel, *dvgate, *dout;
    cudaMalloc(&dvq, vq.size() * 4);  cudaMemcpy(dvq, vq.data(), vq.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dvsr, vsr.size() * 4); cudaMemcpy(dvsr, vsr.data(), vsr.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dvsink, vsink.size() * 4); cudaMemcpy(dvsink, vsink.data(), vsink.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dvrel, vrel.size() * 2); cudaMemcpy(dvrel, vrel.data(), vrel.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&dvgate, vgate.size() * 2); cudaMemcpy(dvgate, vgate.data(), vgate.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&dout, (size_t)V * 24 * 128 * 2);
    std::vector<float> kc(8 * 128), vc(8 * 128);
    for (auto& v : kc) v = nd(rng);
    for (auto& v : vc) v = nd(rng);
    cudaMalloc(&dkc, kc.size() * 4); cudaMemcpy(dkc, kc.data(), kc.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dvc, vc.size() * 4); cudaMemcpy(dvc, vc.data(), vc.size() * 4, cudaMemcpyHostToDevice);

    // run tokens 0..2047 through the session: write K/V, decode, advance (exercises ring wrap at 1024+)
    const int n_tok = 2048;
    const int splits = strata::inkling2::decode_splits(n_tok, 24);
    for (int pos = 0; pos < n_tok; ++pos) {
        k::Inkling2VisitInputs in{};
        in.q_f32 = dvq; in.rel_table = dvrel; in.s_r = dvsr;
        in.sink = dvsink; in.gate = dvgate;
        in.page_ptr_tables = (const k::KvPageQ8SoA* const* const*)sess.page_tables();
        in.conv4_k = sess.conv4_k(); in.conv4_v = sess.conv4_v();
        k::inkling2_decode_visit_step_batched(in, dout, sess.parts_scratch(splits), sess.profiles_scratch(),
                                              dkc, dvc, pos, splits, nullptr);
        if (cudaGetLastError() != cudaSuccess) { std::fprintf(stderr, "launch failed at pos %d\n", pos); return 2; }
    }
    cudaDeviceSynchronize();
    std::vector<uint16_t> out((size_t)V * 24 * 128);
    cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost);
    double sum = 0; int finite = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        __half h; std::memcpy(&h, &out[i], 2);
        const float f = __half2float(h);
        if (std::isfinite(f)) { ++finite; sum += f; }
    }
    std::printf("smoke: %d tokens through the real session (splits=%d), %d/%zu finite outputs, checksum %.6f\n",
                n_tok, splits, finite, out.size(), sum);
    (void)g;
    cudaFree(dvq); cudaFree(dvsr); cudaFree(dvsink); cudaFree(dvrel);
    cudaFree(dvgate); cudaFree(dout); cudaFree(dkc); cudaFree(dvc);
    return (finite == (int)out.size()) ? 0 : 1;
}

// slice 2: the dense spine (embedding row as-is -> RMS norm(s) -> projections) on real pack
// weights: the GPU's Q8_1 activations x exact weight codes (native_mmvq) vs a CPU double gold over
// ggml's Q8_1 reference quantization of the same rows
int dense_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    std::string err;
    const TensorRef* embd = pack.find("token_embd.weight");
    const int E = pack.geo().n_embd;
    if (!embd || embd->ne[0] != (uint64_t)E) { std::fprintf(stderr, "embedding shape\n"); return 2; }
    std::vector<float> embd_rows;
    if (!pack.embedding_f32(embd_rows, err)) { std::fprintf(stderr, "embedding: %s\n", err.c_str()); return 2; }
    const float* embd_h = embd_rows.data();
    int failures = 0;
    for (int layer : {0, 5}) {
        DenseAttnWeights wts;
        if (!load_dense_attn(pack, layer, &wts, nullptr, err)) { std::fprintf(stderr, "L%d: %s\n", layer, err.c_str()); return 2; }
        struct OutBuf { float* d; std::vector<float> h; int n; const char* name; };
        std::vector<OutBuf> outs;
        auto alloc = [&](int n, const char* name) {
            OutBuf b; b.n = n; b.name = name; b.h.resize(n);
            cudaMalloc(&b.d, (size_t)n * 4);
            outs.push_back(b);
        };
        alloc(3072, "q"); alloc(1024, "k"); alloc(1024, "v"); alloc(384, "rel"); alloc(3072, "gate"); alloc(24, "sink");
        const std::string lb = "blk." + std::to_string(layer) + ".";
        std::vector<float> norms_h[3];
        {
            const bool full_layer = (layer % 6 == 5);
            const char* names[3] = {full_layer ? "attn_q_inp_norm.weight" : "attn_norm.weight",
                                    full_layer ? "attn_k_inp_norm.weight" : "attn_norm.weight",
                                    full_layer ? "attn_v_inp_norm.weight" : "attn_norm.weight"};
            for (int j = 0; j < 3; ++j) norms_h[j] = f32_of(pack, lb + names[j]);
        }
        const int token_ids[] = {0, 1, 42};
        for (int tok : token_ids) {
            const float* hid = embd_h + (size_t)tok * E;
            std::vector<float> gpu_normed;
            if (!forward_dense_visit0(wts, hid, 1, outs[0].d, outs[1].d, outs[2].d, outs[3].d, outs[4].d, outs[5].d,
                                      nullptr, err, nullptr, nullptr, &gpu_normed)) { std::fprintf(stderr, "fwd: %s\n", err.c_str()); return 2; }
            cudaDeviceSynchronize();
            // the GPU's normed rows (the dense path's actual inputs) and their Q8_1 form
            std::vector<std::vector<double>> raw(3, std::vector<double>(E)), normed(3, std::vector<double>(E));
            for (int j = 0; j < 3; ++j) {
                for (int i = 0; i < E; ++i) raw[j][i] = gpu_normed[(size_t)j * E + i];
                normed[j] = q81(raw[j]);
            }
            const strata::inkling2::QuantW* pw[6] = {&wts.proj_q, &wts.proj_k, &wts.proj_v, &wts.proj_rel, &wts.proj_gate, &wts.proj_sink};
            static const char* proj_names[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                               "attn_rel.weight", "attn_gate.weight", "attn_sink_proj.weight"};
            static const int proj_x[] = {0, 1, 2, 0, 0, 0};
            for (size_t p = 0; p < outs.size(); ++p) {
                cudaMemcpy(outs[p].h.data(), outs[p].d, (size_t)outs[p].n * 4, cudaMemcpyDeviceToHost);
                const std::vector<float> wt = f32_of(pack, lb + proj_names[p]);
                const int N = outs[p].n;
                // bf16 inputs on both sides, fp32 accumulation on the GPU vs double here: the error is
                // measured against the outputs' rms, not per output (a near-zero product would blow
                // a per-output relative error up for pure rounding)
                double maxabs = 0, sumsq = 0;
                for (int n = 0; n < N; ++n) {
                    double gold = 0;
                    for (int i = 0; i < E; ++i) gold += (pw[p]->type == 0 ? raw[proj_x[p]][i] : normed[proj_x[p]][i]) * (double)wt[(size_t)n * E + i];
                    maxabs = std::max(maxabs, std::fabs(outs[p].h[n] - gold));
                    sumsq += gold * gold;
                }
                const double nrel = maxabs / std::max(1e-9, std::sqrt(sumsq / N));
                const bool bad = nrel > 5e-3;
                if (bad) ++failures;
                std::printf("  dense L%d tok=%d %-5s N=%4d: max|d|/rms %.2e (max|d| %.2e) %s\n", layer, tok, outs[p].name, N, nrel, maxabs, bad ? "FAIL" : "OK");
            }
        }
        for (auto& b : outs) cudaFree(b.d);
        free_dense_attn(&wts);
    }
    return failures == 0 ? 0 : 1;
}

}  // namespace

// slice 2b: visit-0 attention chain on real weights vs CPU double gold (two tokens so the
// convolution mixes the ring). Gold mirrors every step: bf16-rounded projections, the pinned
// Q8_0 quantization, the basalt prep formulas, online softmax + sink + sigmoid gate.
namespace {

int attn_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    std::string err;
    const int E = pack.geo().n_embd;
    const float qk_clip = pack.geo().qk_clip, rel_clip = pack.geo().rel_clip;
    DensePlan* plan = dense_plan_create(nullptr, err);
    if (!plan) { std::fprintf(stderr, "plan: %s\n", err.c_str()); return 2; }
    DenseAttnWeights wts;
    if (!load_dense_attn(pack, 0, &wts, nullptr, err)) { std::fprintf(stderr, "weights: %s\n", err.c_str()); return 2; }
    SessionConfig scfg; scfg.max_ctx = 64;
    Session sess;
    if (!sess.init(scfg, err)) { std::fprintf(stderr, "session: %s\n", err.c_str()); return 2; }
    auto up32 = [&](const char* name) { return upload_f32_of(pack, name); };
    float *d_tk = up32("blk.0.attn_k_conv.weight"), *d_tv = up32("blk.0.attn_v_conv.weight"),
          *d_tq = up32("blk.0.attn_q_clip.weight"), *d_tr = up32("blk.0.attn_rel_clip.weight");
    // the rel-bias table in the kernels' [rel_row][distance] layout (the pack's is distance-major)
    const std::vector<float> h_relb_f = f32_of(pack, "blk.0.attn_rel_bias.weight");
    const std::vector<uint16_t> relb16 = rel_table_fp16(pack, 0);
    if (relb16.empty()) { std::fprintf(stderr, "rel table\n"); return 2; }
    uint16_t* d_relb; cudaMalloc(&d_relb, relb16.size() * 2);
    cudaMemcpy(d_relb, relb16.data(), relb16.size() * 2, cudaMemcpyHostToDevice);
    float *dyq, *dyk, *dyv, *dyr, *dyg, *dys, *dqf, *dsr, *dsink;
    uint16_t* dgate; cudaMalloc(&dgate, 24 * 128 * 2);
    cudaMalloc(&dyq, 3072 * 4); cudaMalloc(&dyk, 1024 * 4); cudaMalloc(&dyv, 1024 * 4);
    cudaMalloc(&dyr, 384 * 4); cudaMalloc(&dyg, 3072 * 4); cudaMalloc(&dys, 24 * 4);
    cudaMalloc(&dqf, 24 * 128 * 4); cudaMalloc(&dsr, 24 * 16 * 4); cudaMalloc(&dsink, 24 * 4);
    uint16_t* dout; cudaMalloc(&dout, 24 * 128 * 2);
    float *dpm, *dpl, *dpa;
    cudaMalloc(&dpm, 24 * 4 * 4); cudaMalloc(&dpl, 24 * 4 * 4); cudaMalloc(&dpa, (size_t)24 * 4 * 128 * 4);
    std::vector<float> embd_rows;
    if (!pack.embedding_f32(embd_rows, err)) { std::fprintf(stderr, "embedding: %s\n", err.c_str()); return 2; }
    const float* embd_h = embd_rows.data();
    // host weights for the gold (dequantized; the projections are Q4_K..Q8_0 in the pack)
    const std::vector<float> h_tk_v = f32_of(pack, "blk.0.attn_k_conv.weight"), h_tv_v = f32_of(pack, "blk.0.attn_v_conv.weight"),
                             h_tq_v = f32_of(pack, "blk.0.attn_q_clip.weight"), h_tr_v = f32_of(pack, "blk.0.attn_rel_clip.weight"),
                             h_norm_v = f32_of(pack, "blk.0.attn_norm.weight");
    const float *h_tk = h_tk_v.data(), *h_tv = h_tv_v.data(), *h_tq = h_tq_v.data(), *h_tr = h_tr_v.data(),
               *h_attn_norm = h_norm_v.data();
    const std::vector<float> w_q_v = f32_of(pack, "blk.0.attn_q.weight"), w_k_v = f32_of(pack, "blk.0.attn_k.weight"),
                             w_v_v = f32_of(pack, "blk.0.attn_v.weight"), w_rel_v = f32_of(pack, "blk.0.attn_rel.weight"),
                             w_gate_v = f32_of(pack, "blk.0.attn_gate.weight"), w_sink_v = f32_of(pack, "blk.0.attn_sink_proj.weight");
    const float *w_q = w_q_v.data(), *w_k = w_k_v.data(), *w_v = w_v_v.data(), *w_rel = w_rel_v.data(),
               *w_gate = w_gate_v.data(), *w_sink = w_sink_v.data();
    std::vector<float> ring_k(3 * 1024, 0.f), ring_v(3 * 1024, 0.f);
    struct GoldKv { std::vector<float> k, v; std::vector<uint16_t> kd, vd; std::vector<uint32_t> kq, vq; };
    std::vector<k::KvPageQ8SoA> pages;   // the kernel's page rows, one per cached position
    int failures = 0;
    // four tokens: position 3 is the first where the conv's oldest tap (pos - 3) maps onto the
    // ring slot this token overwrites (3 slots) - the prep kernel stored before it read until
    // 5b-2, which positions 0..2 cannot see
    const int tokens[4] = {0, 42, 7, 1234};
    for (int step = 0; step < 4; ++step) {
        const int tok = tokens[step], pos = step;
        const float* hid = embd_h + (size_t)tok * E;
        std::vector<float> gpu_normed;
        if (!forward_dense_visit0(wts, hid, 1, dyq, dyk, dyv, dyr, dyg, dys, nullptr, err, nullptr, nullptr, &gpu_normed)) {
            std::fprintf(stderr, "dense: %s\n", err.c_str()); return 2;
        }
        // gate input for the final reduce: fp16 of the gate projection (sigmoid applied in-kernel).
        // The gold rounds the same GPU row: the fp32 projection and a double dot differ by ~1e-6,
        // and at a logit of -5.5 one fp16 step is 0.4% of the sigmoid (step 3, head 13)
        std::vector<float> gate_row(3072);
        {
            cudaMemcpy(gate_row.data(), dyg, 3072 * 4, cudaMemcpyDeviceToHost);
            std::vector<uint16_t> hg16(3072);
            for (int i = 0; i < 3072; ++i) { __half h = __float2half(gate_row[i]); std::memcpy(&hg16[i], &h, 2); }
            cudaMemcpy(dgate, hg16.data(), 3072 * 2, cudaMemcpyHostToDevice);
        }
        bk::inkling2_attn_prep(dyq, dyk, dyv, dyr, dys, d_tk, d_tv, nullptr, nullptr, d_tq, d_tr,
                               sess.visit_conv_ring_k(0), sess.visit_conv_ring_v(0),
                               sess.writable_table(0), pos, true,
                               dqf, dsr, dsink, qk_clip, rel_clip,
                               pack.geo().log_alpha, pack.geo().log_floor, nullptr);
        bk::inkling2_attn_decode(dqf, d_relb, dsr, dsink, dgate, (const k::KvPageQ8SoA* const*)sess.writable_table(0), dout,
                                 dpm, dpl, dpa, pos, pos + 1, true, 4, nullptr);
        if (cudaGetLastError() != cudaSuccess) { std::fprintf(stderr, "launch failed at step %d: %s\n", step, cudaGetErrorString(cudaGetLastError())); return 2; }
        cudaDeviceSynchronize();
        // ---------------- gold ----------------
        // dense spine (the GPU's normed row in its Q8_1 form for the quantized projections, raw for
        // the f32 ones - exactly like --dense-test)
        std::vector<double> xrow(E);
        for (int i = 0; i < E; ++i) xrow[i] = gpu_normed[i];
        const std::vector<double> xq81 = q81(xrow);
        auto gold_proj = [&](const float* w, int N, bool f32w) {
            std::vector<double> out(N);
            for (int n = 0; n < N; ++n) {
                double acc = 0;
                for (int i = 0; i < E; ++i) acc += (f32w ? xrow[i] : xq81[i]) * (double)w[(size_t)n * E + i];
                out[n] = acc;
            }
            return out;
        };
        const auto gq = gold_proj(w_q, 3072, false), gk = gold_proj(w_k, 1024, false), gv = gold_proj(w_v, 1024, false);
        const auto gr = gold_proj(w_rel, 384, false), gs = gold_proj(w_sink, 24, true);
        const float tau = 1.0f;   // SWA layer: no log tau
        // prep: q8 of q, rel, sink
        // the query row in float as the kernels carry it: y_q * q_clip, the L2 clip, tau
        std::vector<float> gold_qf(24 * 128, 0.f), gold_sr(24 * 16, 0.f), gold_sink(24, 0.f);
        for (int h = 0; h < 24; ++h) {
            float q[128]; double ss = 0;
            for (int d = 0; d < 128; ++d) {
                q[d] = (float)gq[h * 128 + d] * h_tq[h * 128 + d];
                ss += (double)q[d] * q[d];
            }
            const float fq = std::min(qk_clip / ((float)std::sqrt(ss) + 1e-6f), 1.0f) * tau * 0.08838834764831845f;   // + the 1/sqrt(128) score scale
            for (int d = 0; d < 128; ++d) gold_qf[h * 128 + d] = q[d] * fq;
            for (int i = 0; i < 16; ++i) gold_sr[h * 16 + i] = (float)gr[h * 16 + i] * h_tr[h * 16 + i];
            double rs = 0;
            for (int i = 0; i < 16; ++i) rs += (double)gold_sr[h * 16 + i] * gold_sr[h * 16 + i];
            const float fr = std::min(rel_clip / ((float)std::sqrt(rs) + 1e-6f), 1.0f) * tau;
            for (int i = 0; i < 16; ++i) gold_sr[h * 16 + i] *= fr;
            gold_sink[h] = (float)gs[h];
        }
        // kv prep into the cache
        GoldKv c;
        c.k.resize(1024); c.v.resize(1024); c.kd.resize(32); c.vd.resize(32); c.kq.resize(256, 0); c.vq.resize(256, 0);
        const float inv_k = std::sqrt(1.f / 5.f);
        for (int ch = 0; ch < 1024; ++ch) {
            const float raw_k = (float)gk[ch], raw_v = (float)gv[ch];
            float acc_k = 0, acc_v = 0;
            for (int j = 0; j < 4; ++j) {
                // the ring has no entry for pos - j < 0 (the kernel yields 0 there); a negative
                // (pos - j) % 3 cast to size_t read before the array until 5b-2
                const float xk = (pos - j == pos) ? raw_k : (pos - j < 0 ? 0.0f : ring_k[(size_t)(pos - j) % 3 * 1024 + ch]);
                const float xv = (pos - j == pos) ? raw_v : (pos - j < 0 ? 0.0f : ring_v[(size_t)(pos - j) % 3 * 1024 + ch]);
                acc_k += h_tk[(size_t)ch * 4 + (3 - j)] * xk;
                acc_v += h_tv[(size_t)ch * 4 + (3 - j)] * xv;
            }
            c.k[ch] = (acc_k + raw_k) * inv_k;
            c.v[ch] = (acc_v + raw_v) * inv_k;
            ring_k[(size_t)pos % 3 * 1024 + ch] = raw_k;
            ring_v[(size_t)pos % 3 * 1024 + ch] = raw_v;
        }
        // note: ring written AFTER both channels read (host order is sequential anyway)
        for (int g = 0; g < 8; ++g) {
            double ssk = 0, ssv = 0;
            for (int d = 0; d < 128; ++d) { ssk += (double)c.k[g * 128 + d] * c.k[g * 128 + d]; ssv += (double)c.v[g * 128 + d] * c.v[g * 128 + d]; }
            const float fk = std::min(qk_clip / ((float)std::sqrt(ssk) + 1e-6f), 1.0f);
            const float fv = 1.0f / std::sqrt((float)(ssv / 128.0) + 1e-6f);
            for (int b = 0; b < 4; ++b) {
                float amk = 0, amv = 0;
                for (int d = 0; d < 32; ++d) { amk = std::max(amk, std::fabs(c.k[g*128+b*32+d] * fk)); amv = std::max(amv, std::fabs(c.v[g*128+b*32+d] * fv)); }
                const float sck = f16_round(amk > 0 ? amk / 127.f : 0.f), scv = f16_round(amv > 0 ? amv / 127.f : 0.f);
                c.kd[g * 4 + b] = f16_bits(sck); c.vd[g * 4 + b] = f16_bits(scv);
                for (int d = 0; d < 32; ++d) {
                    const int ck = sck > 0 ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(c.k[g*128+b*32+d] * fk / sck))) : 0;
                    const int cv = scv > 0 ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(c.v[g*128+b*32+d] * fv / scv))) : 0;
                    c.kq[g * 32 + b * 8 + (d >> 2)] |= (uint32_t)(uint8_t)ck << (8 * (d & 3));
                    c.vq[g * 32 + b * 8 + (d >> 2)] |= (uint32_t)(uint8_t)cv << (8 * (d & 3));
                }
            }
        }
        // the quantisation the prep kernel wrote: the page row and the query/rel/sink rows against
        // the gold (rounding-tolerant, see q8_word_cmp). The attention output alone tolerated a wrong
        // K/V row at pos 3 (the conv ring aliasing until 5b-2), so this is the quantiser's check.
        std::vector<float> gpu_qf(24 * 128), gpu_sr(24 * 16), gpu_sink(24);
        int qbad = 0, kvround = 0, kvbad = 0;
        {
            k::KvPageQ8SoA page{};
            cudaMemcpy(&page, sess.writable_table(0)[(pos >> 6) & 15], sizeof(page), cudaMemcpyDeviceToHost);
            pages.push_back(page);
            cudaMemcpy(gpu_qf.data(), dqf, gpu_qf.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gpu_sr.data(), dsr, gpu_sr.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gpu_sink.data(), dsink, gpu_sink.size() * 4, cudaMemcpyDeviceToHost);
            const int t_idx = pos & 63;
            for (int h = 0; h < 24; ++h) {
                for (int d = 0; d < 128; ++d) if (std::fabs(gpu_qf[h * 128 + d] - gold_qf[h * 128 + d]) > 1e-5 * (1.f + std::fabs(gold_qf[h * 128 + d]))) qbad++;
                for (int i = 0; i < 16; ++i) if (std::fabs(gpu_sr[h * 16 + i] - gold_sr[h * 16 + i]) > 1e-5 * (1.f + std::fabs(gold_sr[h * 16 + i]))) qbad++;
                if (std::fabs(gpu_sink[h] - gold_sink[h]) > 1e-5 * (1.f + std::fabs(gold_sink[h]))) qbad++;
            }
            for (int g = 0; g < 8; ++g) for (int b = 0; b < 4; ++b) {
                for (int lane = 0; lane < 8; ++lane) {
                    const int r = q8_word_cmp(page.k_qs[g][t_idx][b * 8 + lane], c.kq[g * 32 + b * 8 + lane], page.k_d[g][t_idx][b], c.kd[g * 4 + b]);
                    if (r == 2) kvbad++; else kvround += r;
                    const int rv = q8_word_cmp(page.v_qs[g][t_idx][b * 8 + lane], c.vq[g * 32 + b * 8 + lane], page.v_d[g][t_idx][b], c.vd[g * 4 + b]);
                    if (rv == 2) kvbad++; else kvround += rv;
                }
                if (page.k_d[g][t_idx][b] != c.kd[g * 4 + b] && q8_word_cmp(0, 0, page.k_d[g][t_idx][b], c.kd[g * 4 + b]) == 2) kvbad++;
                if (page.v_d[g][t_idx][b] != c.vd[g * 4 + b] && q8_word_cmp(0, 0, page.v_d[g][t_idx][b], c.vd[g * 4 + b]) == 2) kvbad++;
            }
            if (qbad || kvbad) failures++;
        }
        // the attention itself, from the kernel's own quantised inputs (q8/scales/s_r/sink and the
        // pages copied back above): an exact check of the softmax, rel bias, sink and gate math
        std::vector<uint16_t> out(24 * 128);
        cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost);
        double max_ad = 0, max_rel = 0; int bad = 0;
        for (int h = 0; h < 24; ++h) {
            // online softmax over the cached positions with rel bias (dist = pos - cpos < 1024 always here)
            double m = -INFINITY, l = 0;
            std::vector<double> acc(128, 0.0);
            for (int cpos = 0; cpos <= pos; ++cpos) {
                const k::KvPageQ8SoA& pg = pages[cpos];
                const int ti = cpos & 63, g = h / 3;
                double score = 0;
                for (int b = 0; b < 4; ++b) {
                    double s = 0;
                    for (int d = 0; d < 32; ++d) {
                        const int dim = b * 32 + d, byte = dim & 3;
                        const int8_t kc = (int8_t)((pg.k_qs[g][ti][dim >> 2] >> (8 * byte)) & 0xff);
                        s += (double)gpu_qf[h * 128 + dim] * kc;
                    }
                    score += s * (double)f32_from_f16_bits(pg.k_d[g][ti][b]);
                }
                const int dist = pos - cpos;
                double rb = 0;
                for (int i = 0; i < 16; ++i) rb += (double)gpu_sr[h * 16 + i] * (double)f16_round(h_relb_f[dist * 16 + i]);
                score += rb;
                const double mn = std::max(m, score);
                const double al = std::exp(m - mn), pr = std::exp(score - mn);
                m = mn; l = l * al + pr;
                for (int d = 0; d < 128; ++d) {
                    const int b = d / 32, byte = d & 3;
                    const int8_t vc = (int8_t)((pg.v_qs[g][ti][d >> 2] >> (8 * byte)) & 0xff);
                    acc[d] = acc[d] * al + pr * (double)f32_from_f16_bits(pg.v_d[g][ti][b]) * vc;
                }
            }
            const double lse = m + std::log(l);
            const double sink_scale = 1.0 / (1.0 + std::exp((double)gpu_sink[h] - lse));
            const double inv = sink_scale / l;
            for (int d = 0; d < 128; ++d) {
                const double g_ = 1.0 / (1.0 + std::exp(-(double)f16_round(gate_row[h * 128 + d])));
                const double want = acc[d] * inv * g_;
                const double got = f32_from_f16_bits(out[h * 128 + d]);
                const double ad = std::fabs(got - want);
                // the output is fp16: anything past its rounding is the attention math, not noise
                const double tol = 1e-3 * std::fabs(want) + 1e-5;
                if (ad > tol) { bad++; if (bad <= 4) std::printf("    step%d h%d d%d got %.5f want %.5f\n", step, h, d, got, want); }
                max_ad = std::max(max_ad, ad); max_rel = std::max(max_rel, ad / tol);
            }
        }
        if (bad) ++failures;
        std::printf("  attn step=%d (tok %d, %d cached): query/rel/sink bad=%d, page rounding=%d bad=%d | attention max|d|=%.2e (%.3f of fp16 tol) bad=%d %s\n",
                    step, tok, pos + 1, qbad, kvround, kvbad, max_ad, max_rel, bad, (bad || qbad || kvbad) ? "FAIL" : "OK");
    }
    return failures == 0 ? 0 : 1;
}

// 5b-2a: the full layers' dynamic conv taps. Layer 5 (visit 5) is the first full-attention layer:
// its K/V convolution adds per-token, per-head taps to the static per-channel taps - the
// projection of the normed K/V input through attn_{k,v}_conv_proj [32, E], row kv_head*4 + lag
// (reference: llama.cpp convolve(); dynamic = build_lora_mm(conv_proj, inputs[j]), reshaped
// [n_conv, n_head_kv] so tap(h, lag) = row h*4 + lag; the lag window reads the input at pos - lag
// directly; the static taps are reversed as ggml_ssm_conv orders them oldest first). Every earlier
// test passed dyn = nullptr, so this path ran nowhere. Four positions through visit 5's own ring and
// pages against a CPU gold; the gold-without-dyn byte count shows the test is not vacuous (a kernel
// ignoring dyn would have to differ from the gold it is compared with).
int dyn_tap_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    std::string err;
    const int E = pack.geo().n_embd;
    const float qk_clip = pack.geo().qk_clip, rel_clip = pack.geo().rel_clip;
    constexpr int L = 5, V = 5;
    DensePlan* plan = dense_plan_create(nullptr, err);
    if (!plan) { std::fprintf(stderr, "plan: %s\n", err.c_str()); return 2; }
    DenseAttnWeights wts;
    if (!load_dense_attn(pack, L, &wts, nullptr, err)) { std::fprintf(stderr, "weights: %s\n", err.c_str()); return 2; }
    if (!wts.proj_k_conv.data) { std::fprintf(stderr, "layer %d carries no conv_proj\n", L); return 2; }
    SessionConfig scfg; scfg.max_ctx = 64;
    Session sess;
    if (!sess.init(scfg, err)) { std::fprintf(stderr, "session: %s\n", err.c_str()); return 2; }
    const std::string b = "blk." + std::to_string(L) + ".";
    float *d_tk = upload_f32_of(pack, b + "attn_k_conv.weight"), *d_tv = upload_f32_of(pack, b + "attn_v_conv.weight"),
          *d_tq = upload_f32_of(pack, b + "attn_q_clip.weight"), *d_tr = upload_f32_of(pack, b + "attn_rel_clip.weight");
    float *dyq, *dyk, *dyv, *dyr, *dyg, *dys, *dqf, *dsr, *dsink, *ddynk, *ddynv;
    cudaMalloc(&dyq, 3072 * 4); cudaMalloc(&dyk, 1024 * 4); cudaMalloc(&dyv, 1024 * 4);
    cudaMalloc(&dyr, 384 * 4); cudaMalloc(&dyg, 3072 * 4); cudaMalloc(&dys, 24 * 4);
    cudaMalloc(&dqf, 24 * 128 * 4); cudaMalloc(&dsr, 24 * 16 * 4); cudaMalloc(&dsink, 24 * 4);
    cudaMalloc(&ddynk, 32 * 4); cudaMalloc(&ddynv, 32 * 4);
    std::vector<float> embd_rows;
    if (!pack.embedding_f32(embd_rows, err)) { std::fprintf(stderr, "embedding: %s\n", err.c_str()); return 2; }
    const float* embd_h = embd_rows.data();
    // host weights for the gold (dequantized; the projections are Q4_K..Q8_0/BF16 in the pack)
    const std::vector<float> h_tk_v = f32_of(pack, b + "attn_k_conv.weight"), h_tv_v = f32_of(pack, b + "attn_v_conv.weight"),
                             h_norm_v[3] = {f32_of(pack, b + "attn_q_inp_norm.weight"), f32_of(pack, b + "attn_k_inp_norm.weight"),
                                            f32_of(pack, b + "attn_v_inp_norm.weight")};
    const std::vector<float> w_k_v = f32_of(pack, b + "attn_k.weight"), w_v_v = f32_of(pack, b + "attn_v.weight"),
                             w_pk_v = f32_of(pack, b + "attn_k_conv_proj.weight"), w_pv_v = f32_of(pack, b + "attn_v_conv_proj.weight");
    const float *h_tk = h_tk_v.data(), *h_tv = h_tv_v.data();
    const float *h_norm[3] = {h_norm_v[0].data(), h_norm_v[1].data(), h_norm_v[2].data()};
    const float *w_k = w_k_v.data(), *w_v = w_v_v.data(), *w_pk = w_pk_v.data(), *w_pv = w_pv_v.data();
    std::vector<float> ring_k(3 * 1024, 0.f), ring_v(3 * 1024, 0.f);
    struct GoldKv { std::vector<float> k, v; std::vector<uint16_t> kd, vd; std::vector<uint32_t> kq, vq; };
    int failures = 0, vac_bytes = 0;
    const int tokens[4] = {0, 42, 7, 1234};
    const float inv_k = 1.0f / 3.0f;   // full layer: 1/sqrt(2*n_conv + 1)
    auto bf16 = [](double v) { return (double)bk::f32_from_bf16(bk::bf16_from_f32((float)v)); };
    for (int step = 0; step < 4; ++step) {
        const int tok = tokens[step], pos = step;
        const float* hid = embd_h + (size_t)tok * E;
        std::vector<float> gpu_normed;
        if (!forward_dense_visit0(wts, hid, 1, dyq, dyk, dyv, dyr, dyg, dys, nullptr, err, ddynk, ddynv, &gpu_normed)) {
            std::fprintf(stderr, "dense: %s\n", err.c_str()); return 2;
        }
        bk::inkling2_attn_prep(dyq, dyk, dyv, dyr, dys, d_tk, d_tv, ddynk, ddynv, d_tq, d_tr,
                               sess.visit_conv_ring_k(V), sess.visit_conv_ring_v(V),
                               sess.writable_table(V), pos, false,
                               dqf, dsr, dsink, qk_clip, rel_clip,
                               pack.geo().log_alpha, pack.geo().log_floor, nullptr);
        if (cudaGetLastError() != cudaSuccess) { std::fprintf(stderr, "launch failed at step %d: %s\n", step, cudaGetErrorString(cudaGetLastError())); return 2; }
        cudaDeviceSynchronize();
        // ---------------- gold ----------------
        double ms = 0;
        for (int i = 0; i < E; ++i) ms += (double)hid[i] * hid[i];
        const double inv = 1.0 / std::sqrt(ms / E + (double)pack.geo().rms_eps);
        // the normed K/V inputs of the full layer (inputs[1], inputs[2]), bf16 rounded like the Gemm's
        std::vector<double> xn[3];   // the GPU's normed K/V rows in their Q8_1 form (the quantized projections)
        for (int j = 1; j < 3; ++j) {
            std::vector<double> row(E);
            for (int i = 0; i < E; ++i) row[i] = gpu_normed[(size_t)j * E + i];
            xn[j] = q81(row);
        }
        std::vector<std::vector<double>> xraw(3, std::vector<double>(E));
        for (int j = 0; j < 3; ++j) for (int i = 0; i < E; ++i) xraw[j][i] = gpu_normed[(size_t)j * E + i];
        auto gold_proj = [&](const float* w, int N, int x_sel, bool f32w = false) {
            std::vector<double> out(N);
            for (int n = 0; n < N; ++n) {
                double acc = 0;
                for (int i = 0; i < E; ++i) acc += (f32w ? xraw[x_sel][i] : xn[x_sel][i]) * (double)w[(size_t)n * E + i];
                out[n] = acc;
            }
            return out;
        };
        const auto gk = gold_proj(w_k, 1024, 1), gv = gold_proj(w_v, 1024, 2);
        const auto gpk = gold_proj(w_pk, 32, 1, true), gpv = gold_proj(w_pv, 32, 2, true);   // f32 rows: the conv projections
        // the dynamic taps as the Gemm produced them (reported, not asserted: accumulation order)
        double dyn_ad = 0, dyn_max = 0, stat_max = 0;
        {
            std::vector<float> gk32(32), gv32(32);
            cudaMemcpy(gk32.data(), ddynk, 32 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gv32.data(), ddynv, 32 * 4, cudaMemcpyDeviceToHost);
            for (int r = 0; r < 32; ++r) {
                dyn_ad = std::max(dyn_ad, std::fabs((double)gk32[r] - gpk[r]));
                dyn_ad = std::max(dyn_ad, std::fabs((double)gv32[r] - gpv[r]));
                dyn_max = std::max(dyn_max, std::fabs(gpk[r]));
                dyn_max = std::max(dyn_max, std::fabs(gpv[r]));
            }
            for (int c = 0; c < 1024; ++c) for (int j = 0; j < 4; ++j) stat_max = std::max(stat_max, std::fabs((double)h_tk[c * 4 + j]));
        }
        // the q8/rel/sink side of the prep does not touch the taps; the pages are the subject
        GoldKv c, c0;
        for (GoldKv* cc : {&c, &c0}) { cc->k.resize(1024); cc->v.resize(1024); cc->kd.resize(32); cc->vd.resize(32); cc->kq.resize(256, 0); cc->vq.resize(256, 0); }
        for (int ch = 0; ch < 1024; ++ch) {
            const float raw_k = (float)gk[ch], raw_v = (float)gv[ch];
            const int g = ch / 128;
            float acc_k[2] = {0, 0}, acc_v[2] = {0, 0};
            for (int j = 0; j < 4; ++j) {
                const float xk = (pos - j == pos) ? raw_k : (pos - j < 0 ? 0.0f : ring_k[(size_t)(pos - j) % 3 * 1024 + ch]);
                const float xv = (pos - j == pos) ? raw_v : (pos - j < 0 ? 0.0f : ring_v[(size_t)(pos - j) % 3 * 1024 + ch]);
                const float tk = h_tk[(size_t)ch * 4 + (3 - j)], tv = h_tv[(size_t)ch * 4 + (3 - j)];
                const float dk = (float)gpk[g * 4 + j], dv = (float)gpv[g * 4 + j];
                acc_k[0] += (tk + dk) * xk; acc_v[0] += (tv + dv) * xv;   // with the dynamic taps
                acc_k[1] += tk * xk;         acc_v[1] += tv * xv;          // without
            }
            c.k[ch] = (acc_k[0] + raw_k) * inv_k; c.v[ch] = (acc_v[0] + raw_v) * inv_k;
            c0.k[ch] = (acc_k[1] + raw_k) * inv_k; c0.v[ch] = (acc_v[1] + raw_v) * inv_k;
            ring_k[(size_t)pos % 3 * 1024 + ch] = raw_k;
            ring_v[(size_t)pos % 3 * 1024 + ch] = raw_v;
        }
        for (GoldKv* cc : {&c, &c0}) {
            for (int g = 0; g < 8; ++g) {
                double ssk = 0, ssv = 0;
                for (int d = 0; d < 128; ++d) { ssk += (double)cc->k[g * 128 + d] * cc->k[g * 128 + d]; ssv += (double)cc->v[g * 128 + d] * cc->v[g * 128 + d]; }
                const float fk = std::min(qk_clip / ((float)std::sqrt(ssk) + 1e-6f), 1.0f);
                const float fv = 1.0f / std::sqrt((float)(ssv / 128.0) + 1e-6f);
                for (int bb = 0; bb < 4; ++bb) {
                    float amk = 0, amv = 0;
                    for (int d = 0; d < 32; ++d) { amk = std::max(amk, std::fabs(cc->k[g*128+bb*32+d] * fk)); amv = std::max(amv, std::fabs(cc->v[g*128+bb*32+d] * fv)); }
                    const float sck = f16_round(amk > 0 ? amk / 127.f : 0.f), scv = f16_round(amv > 0 ? amv / 127.f : 0.f);
                    cc->kd[g * 4 + bb] = f16_bits(sck); cc->vd[g * 4 + bb] = f16_bits(scv);
                    for (int d = 0; d < 32; ++d) {
                        const int ck = sck > 0 ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(cc->k[g*128+bb*32+d] * fk / sck))) : 0;
                        const int cv = scv > 0 ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(cc->v[g*128+bb*32+d] * fv / scv))) : 0;
                        cc->kq[g * 32 + bb * 8 + (d >> 2)] |= (uint32_t)(uint8_t)ck << (8 * (d & 3));
                        cc->vq[g * 32 + bb * 8 + (d >> 2)] |= (uint32_t)(uint8_t)cv << (8 * (d & 3));
                    }
                }
            }
        }
        int vd = 0;
        for (int i = 0; i < 256; ++i) vd += (c.kq[i] != c0.kq[i]) + (c.vq[i] != c0.vq[i]);
        for (int i = 0; i < 32; ++i) vd += (c.kd[i] != c0.kd[i]) + (c.vd[i] != c0.vd[i]);
        vac_bytes += vd;
        // the page row the prep kernel wrote for visit 5 (full pages: index pos >> 6)
        k::KvPageQ8SoA page{};
        cudaMemcpy(&page, sess.writable_table(V)[pos >> 6], sizeof(page), cudaMemcpyDeviceToHost);
        const int t_idx = pos & 63;
        int kvbad = 0, nbad[4] = {0, 0, 0, 0};
        for (int g = 0; g < 8; ++g) for (int bb = 0; bb < 4; ++bb) {
            for (int lane = 0; lane < 8; ++lane) {
                if (page.k_qs[g][t_idx][bb * 8 + lane] != c.kq[g * 32 + bb * 8 + lane]) { kvbad++; nbad[0]++; }
                if (page.v_qs[g][t_idx][bb * 8 + lane] != c.vq[g * 32 + bb * 8 + lane]) { kvbad++; nbad[1]++; }
            }
            if (page.k_d[g][t_idx][bb] != c.kd[g * 4 + bb]) { kvbad++; nbad[2]++; }
            if (page.v_d[g][t_idx][bb] != c.vd[g * 4 + bb]) { kvbad++; nbad[3]++; }
        }
        if (kvbad) failures++;
        if (kvbad && step == 0)
            std::printf("    first mismatches: k_qs g0 b0 lane0 gpu=%08x gold=%08x | v_qs gpu=%08x gold=%08x | k_d gpu=%04x gold=%04x v_d gpu=%04x gold=%04x\n",
                        page.k_qs[0][t_idx][0], c.kq[0], page.v_qs[0][t_idx][0], c.vq[0], page.k_d[0][t_idx][0], c.kd[0], page.v_d[0][t_idx][0], c.vd[0]);
        std::printf("  dyn-tap step=%d (tok %d): page words differing=%d (kq %d vq %d kd %d vd %d) %s | dyn-vs-gold max|d|=%.2e (max|dyn|=%.3f, max|static|=%.3f) | gold with/without dyn: %d words differ\n",
                    step, tok, kvbad, nbad[0], nbad[1], nbad[2], nbad[3], kvbad ? "FAIL" : "OK", dyn_ad, dyn_max, stat_max, vd);
    }
    if (vac_bytes == 0) { failures++; std::printf("    VACUOUS: the dynamic taps changed no quantised K/V byte\n"); }
    return failures == 0 ? 0 : 1;
}

// slice 2c increment 1: the full visit-0 chain INCLUDING the embedding norm (basalt forward),
// the output projection and post-attention (residual convolution, boundary residual,
// single-state mix, MLP RMS) vs a CPU double gold mirroring every rounding.
int visit_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    std::string err;
    const int E = pack.geo().n_embd;
    const float qk_clip = pack.geo().qk_clip, rel_clip = pack.geo().rel_clip;
    DensePlan* plan = dense_plan_create(nullptr, err);
    if (!plan) { std::fprintf(stderr, "plan: %s\n", err.c_str()); return 2; }
    DenseAttnWeights wts;
    PostAttnWeights paw;
    if (!load_dense_attn(pack, 0, &wts, nullptr, err)) { std::fprintf(stderr, "dense w: %s\n", err.c_str()); return 2; }
    if (!load_post_attn(pack, 0, &paw, nullptr, err)) { std::fprintf(stderr, "post w: %s\n", err.c_str()); return 2; }
    SessionConfig scfg; scfg.max_ctx = 64;
    Session sess;
    if (!sess.init(scfg, err)) { std::fprintf(stderr, "session: %s\n", err.c_str()); return 2; }
    float *d_tk = upload_f32_of(pack, "blk.0.attn_k_conv.weight"), *d_tv = upload_f32_of(pack, "blk.0.attn_v_conv.weight"),
          *d_tq = upload_f32_of(pack, "blk.0.attn_q_clip.weight"), *d_tr = upload_f32_of(pack, "blk.0.attn_rel_clip.weight");
    const std::vector<float> h_relb_f = f32_of(pack, "blk.0.attn_rel_bias.weight");
    const std::vector<uint16_t> relb16 = rel_table_fp16(pack, 0);
    if (relb16.empty()) { std::fprintf(stderr, "rel table\n"); return 2; }
    uint16_t* d_relb; cudaMalloc(&d_relb, relb16.size() * 2);
    cudaMemcpy(d_relb, relb16.data(), relb16.size() * 2, cudaMemcpyHostToDevice);
    float *dyq, *dyk, *dyv, *dyr, *dyg, *dys, *dqf, *dsr, *dsink;
    uint16_t* dgate; cudaMalloc(&dgate, 24 * 128 * 2);
    cudaMalloc(&dyq, 3072 * 4); cudaMalloc(&dyk, 1024 * 4); cudaMalloc(&dyv, 1024 * 4);
    cudaMalloc(&dyr, 384 * 4); cudaMalloc(&dyg, 3072 * 4); cudaMalloc(&dys, 24 * 4);
    cudaMalloc(&dqf, 24 * 128 * 4); cudaMalloc(&dsr, 24 * 16 * 4); cudaMalloc(&dsink, 24 * 4);
    uint16_t* dout; cudaMalloc(&dout, 24 * 128 * 2);
    float *dpm, *dpl, *dpa;
    cudaMalloc(&dpm, 24 * 4 * 4); cudaMalloc(&dpl, 24 * 4 * 4); cudaMalloc(&dpa, (size_t)24 * 4 * 128 * 4);
    float* dx0; cudaMalloc(&dx0, E * 4);
    float *dresid, *dmlp; cudaMalloc(&dresid, E * 4); cudaMalloc(&dmlp, E * 4);
    float* da_ring; cudaMalloc(&da_ring, (size_t)3 * E * 4); cudaMemset(da_ring, 0, (size_t)3 * E * 4);
    float* dhid_dev; cudaMalloc(&dhid_dev, E * 4);
    uint8_t* dq8_attn; cudaMalloc(&dq8_attn, 4096); float* dattn_f32; cudaMalloc(&dattn_f32, 3072 * 4);
    std::vector<float> embd_rows;
    if (!pack.embedding_f32(embd_rows, err)) { std::fprintf(stderr, "embedding: %s\n", err.c_str()); return 2; }
    const float* embd_h = embd_rows.data();
    // host weights for the gold (dequantized; the projections are Q4_K..Q8_0/BF16 in the pack)
    const std::vector<float> h_embn_v = f32_of(pack, "token_embd_norm.weight"),
                             h_tk_v = f32_of(pack, "blk.0.attn_k_conv.weight"), h_tv_v = f32_of(pack, "blk.0.attn_v_conv.weight"),
                             h_tq_v = f32_of(pack, "blk.0.attn_q_clip.weight"), h_tr_v = f32_of(pack, "blk.0.attn_rel_clip.weight"),
                             h_attn_norm_v = f32_of(pack, "blk.0.attn_norm.weight"), h_ffn_norm_v = f32_of(pack, "blk.0.ffn_norm.weight"),
                             h_taps_post_v = f32_of(pack, "blk.0.attn_post_conv.weight"), h_proj_out_v = f32_of(pack, "blk.0.attn_output.weight"),
                             w_q_v = f32_of(pack, "blk.0.attn_q.weight"), w_k_v = f32_of(pack, "blk.0.attn_k.weight"),
                             w_v_v = f32_of(pack, "blk.0.attn_v.weight"), w_rel_v = f32_of(pack, "blk.0.attn_rel.weight"),
                             w_gate_v = f32_of(pack, "blk.0.attn_gate.weight"), w_sink_v = f32_of(pack, "blk.0.attn_sink_proj.weight");
    const float *h_embn = h_embn_v.data(), *h_tk = h_tk_v.data(), *h_tv = h_tv_v.data(), *h_tq = h_tq_v.data(), *h_tr = h_tr_v.data(),
               *h_attn_norm = h_attn_norm_v.data(), *h_ffn_norm = h_ffn_norm_v.data(), *h_taps_post = h_taps_post_v.data(),
               *h_proj_out = h_proj_out_v.data();
    const float *w_q = w_q_v.data(), *w_k = w_k_v.data(), *w_v = w_v_v.data(), *w_rel = w_rel_v.data(),
               *w_gate = w_gate_v.data(), *w_sink = w_sink_v.data();
    std::vector<float> ring_k(3 * 1024, 0.f), ring_v(3 * 1024, 0.f), ring_a(3 * E, 0.f);
    struct GoldKv { std::vector<float> k, v; std::vector<uint16_t> kd, vd; std::vector<uint32_t> kq, vq; };
    std::vector<k::KvPageQ8SoA> pages;
    std::vector<float> gpu_qf(24 * 128), gpu_sr(24 * 16), gpu_sink(24);
    int failures = 0;
    const int tokens[4] = {0, 42, 7, 1234};
    auto bf16 = [&](double v) { return (double)bk::f32_from_bf16(bk::bf16_from_f32((float)v)); };
    for (int step = 0; step < 4; ++step) {
        const int tok = tokens[step], pos = step;
        const float* emb = embd_h + (size_t)tok * E;
        forward_embed_norm(paw, emb, dx0, nullptr);
        cudaMemcpy(dhid_dev, dx0, E * 4, cudaMemcpyDeviceToDevice);
        std::vector<float> x0(E);
        cudaMemcpy(x0.data(), dx0, E * 4, cudaMemcpyDeviceToHost);
        std::vector<float> gate_row(3072);
        const float* hid = x0.data();
        std::vector<float> gpu_normed;
        if (!forward_dense_visit0(wts, hid, 1, dyq, dyk, dyv, dyr, dyg, dys, nullptr, err, nullptr, nullptr, &gpu_normed)) {
            std::fprintf(stderr, "dense: %s\n", err.c_str()); return 2;
        }
        {
            cudaMemcpy(gate_row.data(), dyg, 3072 * 4, cudaMemcpyDeviceToHost);
            std::vector<uint16_t> hg16(3072);
            for (int i = 0; i < 3072; ++i) { __half h = __float2half(gate_row[i]); std::memcpy(&hg16[i], &h, 2); }
            cudaMemcpy(dgate, hg16.data(), 3072 * 2, cudaMemcpyHostToDevice);
        }
        bk::inkling2_attn_prep(dyq, dyk, dyv, dyr, dys, d_tk, d_tv, nullptr, nullptr, d_tq, d_tr,
                               sess.visit_conv_ring_k(0), sess.visit_conv_ring_v(0),
                               sess.writable_table(0), pos, true,
                               dqf, dsr, dsink, qk_clip, rel_clip,
                               pack.geo().log_alpha, pack.geo().log_floor, nullptr);
        bk::inkling2_attn_decode(dqf, d_relb, dsr, dsink, dgate, (const k::KvPageQ8SoA* const*)sess.writable_table(0),
                                 dout, dpm, dpl, dpa, pos, pos + 1, true, 4, nullptr);
        if (!forward_post_attn(paw, dout, dhid_dev, /*boundary*/ 1, pos, nullptr, dresid, dmlp, da_ring, dq8_attn, dattn_f32, nullptr, err)) {
            std::fprintf(stderr, "post: %s\n", err.c_str()); return 2;
        }
        if (cudaGetLastError() != cudaSuccess) { std::fprintf(stderr, "launch fail step %d\n", step); return 2; }
        cudaDeviceSynchronize();
        // ---- gold ----
        std::vector<double> x0g(E), xn(E);
        {
            double ms = 0;
            for (int i = 0; i < E; ++i) ms += (double)emb[i] * emb[i];
            const double inv = 1.0 / std::sqrt(ms / E + (double)pack.geo().rms_eps);
            for (int i = 0; i < E; ++i) x0g[i] = (double)emb[i] * inv * h_embn[i];
            double ms2 = 0;
            for (int i = 0; i < E; ++i) ms2 += x0g[i] * x0g[i];
            const double inv2 = 1.0 / std::sqrt(ms2 / E + (double)pack.geo().rms_eps);
            std::vector<double> row(E);
            for (int i = 0; i < E; ++i) row[i] = gpu_normed[i];   // the GPU's normed input row
            xn = q81(row);
        }
        auto proj_gold = [&](const float* w, int N) {
            std::vector<double> out(N);
            for (int n = 0; n < N; ++n) {
                double acc = 0;
                for (int i = 0; i < E; ++i) acc += xn[i] * (double)w[(size_t)n * E + i];
                out[n] = acc;
            }
            return out;
        };
        const auto gq = proj_gold(w_q, 3072), gk = proj_gold(w_k, 1024), gv = proj_gold(w_v, 1024);
        const auto gr = proj_gold(w_rel, 384), gs = proj_gold(w_sink, 24);
        std::vector<float> gold_qf(24 * 128, 0.f), gold_sr(24 * 16, 0.f), gold_sink(24, 0.f);
        const float tau = 1.0f;   // SWA layer: no log tau
        for (int h = 0; h < 24; ++h) {
            float q[128]; double ss = 0;
            for (int d = 0; d < 128; ++d) { q[d] = (float)gq[h * 128 + d] * h_tq[h * 128 + d]; ss += (double)q[d] * q[d]; }
            const float fq = std::min(qk_clip / ((float)std::sqrt(ss) + 1e-6f), 1.0f) * tau * 0.08838834764831845f;   // + the 1/sqrt(128) score scale
            for (int d = 0; d < 128; ++d) gold_qf[h * 128 + d] = q[d] * fq;
            for (int i = 0; i < 16; ++i) gold_sr[h * 16 + i] = (float)gr[h * 16 + i] * h_tr[h * 16 + i];
            double rs = 0;
            for (int i = 0; i < 16; ++i) rs += (double)gold_sr[h * 16 + i] * gold_sr[h * 16 + i];
            const float fr = std::min(rel_clip / ((float)std::sqrt(rs) + 1e-6f), 1.0f);
            for (int i = 0; i < 16; ++i) gold_sr[h * 16 + i] *= fr;
            gold_sink[h] = (float)gs[h];
        }
        GoldKv c;
        c.k.resize(1024); c.v.resize(1024); c.kd.resize(32); c.vd.resize(32); c.kq.resize(256, 0); c.vq.resize(256, 0);
        const float inv_k = std::sqrt(1.f / 5.f);
        for (int ch = 0; ch < 1024; ++ch) {
            const float raw_k = (float)gk[ch], raw_v = (float)gv[ch];
            float ack = 0, acv = 0;
            for (int j = 0; j < 4; ++j) {
                const float xk = (pos - j == pos) ? raw_k : (pos - j < 0 ? 0.0f : ring_k[(size_t)(pos - j) % 3 * 1024 + ch]);
                const float xv = (pos - j == pos) ? raw_v : (pos - j < 0 ? 0.0f : ring_v[(size_t)(pos - j) % 3 * 1024 + ch]);
                ack += h_tk[(size_t)ch * 4 + (3 - j)] * xk;
                acv += h_tv[(size_t)ch * 4 + (3 - j)] * xv;
            }
            c.k[ch] = (ack + raw_k) * inv_k;
            c.v[ch] = (acv + raw_v) * inv_k;
        }
        for (int ch = 0; ch < 1024; ++ch) {
            ring_k[(size_t)pos % 3 * 1024 + ch] = (float)gk[ch];
            ring_v[(size_t)pos % 3 * 1024 + ch] = (float)gv[ch];
        }
        for (int g = 0; g < 8; ++g) {
            double ssk = 0, ssv = 0;
            for (int d = 0; d < 128; ++d) { ssk += (double)c.k[g*128+d] * c.k[g*128+d]; ssv += (double)c.v[g*128+d] * c.v[g*128+d]; }
            const float fk = std::min(qk_clip / ((float)std::sqrt(ssk) + 1e-6f), 1.0f);
            const float fv = 1.0f / std::sqrt((float)(ssv / 128.0) + 1e-6f);
            for (int b = 0; b < 4; ++b) {
                float amk = 0, amv = 0;
                for (int d = 0; d < 32; ++d) { amk = std::max(amk, std::fabs(c.k[g*128+b*32+d] * fk)); amv = std::max(amv, std::fabs(c.v[g*128+b*32+d] * fv)); }
                const float sck = f16_round(amk > 0 ? amk / 127.f : 0.f), scv = f16_round(amv > 0 ? amv / 127.f : 0.f);
                c.kd[g * 4 + b] = f16_bits(sck); c.vd[g * 4 + b] = f16_bits(scv);
                for (int d = 0; d < 32; ++d) {
                    const int ck = sck > 0 ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(c.k[g*128+b*32+d] * fk / sck))) : 0;
                    const int cv = scv > 0 ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(c.v[g*128+b*32+d] * fv / scv))) : 0;
                    c.kq[g * 32 + b * 8 + (d >> 2)] |= (uint32_t)(uint8_t)ck << (8 * (d & 3));
                    c.vq[g * 32 + b * 8 + (d >> 2)] |= (uint32_t)(uint8_t)cv << (8 * (d & 3));
                }
            }
        }
        // the attention from the kernel's own quantised inputs (as --attn-test does): the page row
        // and the query/rel/sink rows of this position copied back, the pages of the earlier ones kept
        {
            k::KvPageQ8SoA page{};
            cudaMemcpy(&page, sess.writable_table(0)[(pos >> 6) & 15], sizeof(page), cudaMemcpyDeviceToHost);
            pages.push_back(page);
            cudaMemcpy(gpu_qf.data(), dqf, gpu_qf.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gpu_sr.data(), dsr, gpu_sr.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gpu_sink.data(), dsink, gpu_sink.size() * 4, cudaMemcpyDeviceToHost);
        }
        std::vector<double> att_out(3072, 0.0);
        for (int h = 0; h < 24; ++h) {
            double m = -INFINITY, l = 0;
            std::vector<double> acc(128, 0.0);
            for (int cpos = 0; cpos <= pos; ++cpos) {
                const k::KvPageQ8SoA& pg = pages[cpos];
                const int ti = cpos & 63, g = h / 3;
                double score = 0;
                for (int b = 0; b < 4; ++b) {
                    double sb = 0;
                    for (int d = 0; d < 32; ++d) {
                        const int dim = b * 32 + d, byte = dim & 3;
                        const int8_t kc = (int8_t)((pg.k_qs[g][ti][dim >> 2] >> (8 * byte)) & 0xff);
                        sb += (double)gpu_qf[h * 128 + dim] * kc;
                    }
                    score += sb * (double)f32_from_f16_bits(pg.k_d[g][ti][b]);
                }
                const int dist = pos - cpos;
                double rb = 0;
                for (int i = 0; i < 16; ++i) rb += (double)gpu_sr[h * 16 + i] * (double)f16_round(h_relb_f[dist * 16 + i]);
                score += rb;
                const double mn = std::max(m, score);
                const double al = std::exp(m - mn), pr = std::exp(score - mn);
                m = mn; l = l * al + pr;
                for (int d = 0; d < 128; ++d) {
                    const int b = d / 32, byte = d & 3;
                    const int8_t vc = (int8_t)((pg.v_qs[g][ti][d >> 2] >> (8 * byte)) & 0xff);
                    acc[d] = acc[d] * al + pr * (double)f32_from_f16_bits(pg.v_d[g][ti][b]) * vc;
                }
            }
            const double lse = m + std::log(l);
            const double sink_scale = 1.0 / (1.0 + std::exp((double)gpu_sink[h] - lse));
            const double inv = sink_scale / l;
            for (int d = 0; d < 128; ++d) {
                const double g_ = 1.0 / (1.0 + std::exp(-(double)f16_round(gate_row[h * 128 + d])));
                att_out[h * 128 + d] = f16_round((float)(acc[d] * inv * g_));
            }
        }
        std::vector<double> oproj(E);
        {
            std::vector<double> arow(3072);
            for (int i = 0; i < 3072; ++i) arow[i] = att_out[i];   // the fp16 attention row, as f32
            const std::vector<double> aq = q81(arow);
            for (int n = 0; n < E; ++n) {
                double acc = 0;
                for (int i = 0; i < 3072; ++i) acc += aq[i] * (double)h_proj_out[(size_t)n * 3072 + i];
                oproj[n] = acc;
            }
        }
        std::vector<double> resid_g(E), mlp_g(E);
        double ms = 0;
        for (int ch = 0; ch < E; ++ch) {
            double acc = 0;
            for (int j = 0; j < 4; ++j) {
                const double x = (pos - j == pos) ? oproj[ch] : (pos - j >= 0 ? ring_a[(size_t)(pos - j) % 3 * E + ch] : 0.0);
                acc += (double)h_taps_post[(size_t)ch * 4 + (3 - j)] * x;
            }
            const double conv = (acc + oproj[ch]) * std::sqrt(1.0 / 5.0);
            resid_g[ch] = conv;
            ring_a[(size_t)pos % 3 * E + ch] = oproj[ch];
        }
        for (int ch = 0; ch < E; ++ch) ms += resid_g[ch] * resid_g[ch];
        const double rinv = 1.0 / std::sqrt(ms / E + (double)pack.geo().rms_eps);
        for (int ch = 0; ch < E; ++ch) mlp_g[ch] = resid_g[ch] * rinv * h_ffn_norm[ch];
        std::vector<float> h_resid(E), h_mlp(E);
        cudaMemcpy(h_resid.data(), dresid, E * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mlp.data(), dmlp, E * 4, cudaMemcpyDeviceToHost);
        double mr = 0, mm = 0;
        for (int ch = 0; ch < E; ++ch) {
            mr = std::max(mr, std::fabs((double)h_resid[ch] - resid_g[ch]));
            mm = std::max(mm, std::fabs((double)h_mlp[ch] - mlp_g[ch]));
        }
        const bool bad = mr > 3e-3 || mm > 3e-3;
        if (bad) ++failures;
        std::printf("  visit step=%d: resid max|d|=%.2e mlp max|d|=%.2e %s\n", step, mr, mm, bad ? "FAIL" : "OK");
    }
    return failures == 0 ? 0 : 1;
}

// slice 2c increment 2: the loop controller (basalt ctrl_down/up/blend) on real layer-6 weights
// for the q and ffn streams vs a CPU double gold with bf16 mirrors.
int ctrl_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    std::string err;
    const int E = pack.geo().n_embd, R = 64;
    DensePlan* plan = dense_plan_create(nullptr, err);
    if (!plan) { std::fprintf(stderr, "plan: %s\n", err.c_str()); return 2; }
    CtrlWeights cw;
    if (!load_ctrl(pack, 6, &cw, nullptr, err)) { std::fprintf(stderr, "ctrl w: %s\n", err.c_str()); return 2; }
    std::vector<float> embd_rows;
    if (!pack.embedding_f32(embd_rows, err)) { std::fprintf(stderr, "embedding: %s\n", err.c_str()); return 2; }
    const float* embd_h = embd_rows.data();
    float *ddest, *dmsg, *dout, *dscr;
    cudaMalloc(&ddest, E * 4); cudaMalloc(&dmsg, E * 4);
    cudaMalloc(&dout, E * 4); cudaMalloc(&dscr, ctrl_scratch_bytes(E));
    std::vector<float> norm_q_h = f32_of(pack, "blk.6.attn_norm.weight"), norm_f_h = f32_of(pack, "blk.6.ffn_norm.weight");
    float *dnq = upload_f32_of(pack, "blk.6.attn_norm.weight"), *dnf = upload_f32_of(pack, "blk.6.ffn_norm.weight");
    static const char* stream_names[4] = {"attn", "k", "v", "mlp"};
    int failures = 0;
    const int toks[2][2] = {{0, 42}, {7, 1234}};
    for (int cas = 0; cas < 2; ++cas) {
        std::vector<float> dest(embd_h + (size_t)toks[cas][0] * E, embd_h + (size_t)(toks[cas][0] + 1) * E);
        std::vector<float> msg(embd_h + (size_t)toks[cas][1] * E, embd_h + (size_t)(toks[cas][1] + 1) * E);
        cudaMemcpy(ddest, dest.data(), E * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dmsg, msg.data(), E * 4, cudaMemcpyHostToDevice);
        for (int st : {0, 3}) {
            float* norm = st == 3 ? dnf : dnq;
            const std::vector<float>& norm_h = st == 3 ? norm_f_h : norm_q_h;
            if (!forward_controller(cw, st, ddest, dmsg, norm, dout, dscr, plan, nullptr, err)) {
                std::fprintf(stderr, "ctrl: %s\n", err.c_str()); return 2;
            }
            cudaDeviceSynchronize();
            std::vector<float> out(E);
            cudaMemcpy(out.data(), dout, E * 4, cudaMemcpyDeviceToHost);
            // gold
            auto bf16 = [&](double v) { return (double)bk::f32_from_bf16(bk::bf16_from_f32((float)v)); };
            double sd = 0, sm = 0;
            for (int i = 0; i < E; ++i) { sd += (double)dest[i] * dest[i]; sm += (double)msg[i] * msg[i]; }
            const double id = 1.0 / std::sqrt(sd / E + 1e-6), im = 1.0 / std::sqrt(sm / E + 1e-6);
            const std::string cb = "blk.6.loop_" + std::string(stream_names[st]) + "_";
            const std::vector<float> wd_v = f32_of(pack, cb + "down.weight"), wg_v = f32_of(pack, cb + "gain.weight"),
                                    wf_v = f32_of(pack, cb + "forget.weight");
            const float *wd = wd_v.data(), *wg = wg_v.data(), *wf = wf_v.data();
            std::vector<double> yrank(R, 0.0);
            for (int o = 0; o < R; ++o) {
                double acc = 0;
                for (int i = 0; i < E; ++i) acc += (double)wd[(size_t)o * 2 * E + i] * (double)(float)(dest[i] * id);
                for (int i = 0; i < E; ++i) acc += (double)wd[(size_t)o * 2 * E + E + i] * (double)(float)(msg[i] * im);
                yrank[o] = acc;
            }
            std::vector<double> gf(2 * E, 0.0);
            for (int c = 0; c < 2 * E; ++c) {
                double acc = 0;
                for (int r = 0; r < R; ++r)
                    acc += (double)(c < E ? wg[(size_t)c * R + r] : wf[(size_t)(c - E) * R + r]) * (double)yrank[r];
                gf[c] = acc;
            }
            double ms = 0;
            std::vector<double> gold(E);
            for (int c = 0; c < E; ++c) {
                const double g = std::tanh(gf[c]), f = std::tanh(gf[E + c]);
                const double y = (1.0 - f) * dest[c] + g * msg[c];
                gold[c] = y;
                ms += y * y;
            }
            const double ri = 1.0 / std::sqrt(ms / E + 1e-6);
            double maxd = 0;
            for (int c = 0; c < E; ++c) {
                gold[c] *= ri * norm_h[c];
                maxd = std::max(maxd, std::fabs((double)out[c] - gold[c]));
            }
            const bool bad = maxd > 2e-2;
            if (bad) ++failures;
            std::printf("  ctrl case=%d stream=%-3s: max|d|=%.2e %s\n", cas, stream_names[st], maxd, bad ? "FAIL" : "OK");
        }
    }
    free_ctrl(&cw);
    dense_plan_free(plan);
    return failures == 0 ? 0 : 1;
}

// slice 2c increment 3a: the router on real layer-6 weights vs CPU double gold (bf16 mirrors):
// selection by sigmoid+bias, weights = unbiased sigmoid normalised over the chosen * 8.
int router_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    std::string err;
    const int E = pack.geo().n_embd, NE = pack.geo().n_expert, K = pack.geo().n_used;
    DensePlan* plan = dense_plan_create(nullptr, err);
    if (!plan) { std::fprintf(stderr, "plan: %s\n", err.c_str()); return 2; }
    RouterWeights rw;
    if (!load_router(pack, 6, &rw, nullptr, err)) { std::fprintf(stderr, "router w: %s\n", err.c_str()); return 2; }
    std::vector<float> embd;
    if (!pack.embedding_f32(embd, err)) { std::fprintf(stderr, "embd: %s\n", err.c_str()); return 2; }
    const std::vector<float> h_w_v = f32_of(pack, "blk.6.ffn_gate_inp.weight"), h_bias_v = f32_of(pack, "blk.6.exp_probs_b.bias");
    const float *h_w = h_w_v.data(), *h_bias = h_bias_v.data();
    float *dx, *dlog, *dw;
    int32_t* dids;
    cudaMalloc(&dx, E * 4); cudaMalloc(&dlog, NE * 4); cudaMalloc(&dw, K * 4); cudaMalloc(&dids, K * 4);
    int failures = 0;
    for (int tok : {0, 42, 777}) {
        std::vector<float> x(embd.data() + (size_t)tok * E, embd.data() + (size_t)(tok + 1) * E);
        cudaMemcpy(dx, x.data(), E * 4, cudaMemcpyHostToDevice);
        if (!forward_router(rw, dx, dids, dw, dlog, plan, nullptr, err)) { std::fprintf(stderr, "router: %s\n", err.c_str()); return 2; }
        cudaDeviceSynchronize();
        std::vector<int32_t> ids(K);
        std::vector<float> wts(K);
        cudaMemcpy(ids.data(), dids, K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(wts.data(), dw, K * 4, cudaMemcpyDeviceToHost);
        auto bf16 = [&](double v) { return (double)bk::f32_from_bf16(bk::bf16_from_f32((float)v)); };
        std::vector<double> logit(NE), sig(NE), sel(NE);
        for (int e = 0; e < NE; ++e) {
            double acc = 0;
            for (int i = 0; i < E; ++i) acc += (double)x[i] * (double)h_w[(size_t)e * E + i];   // the router is fp32 end to end
            logit[e] = acc;
            sig[e] = 1.0 / (1.0 + std::exp(-acc));
            sel[e] = sig[e] + h_bias[e];
        }
        std::vector<int> order(NE);
        for (int e = 0; e < NE; ++e) order[e] = e;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sel[a] > sel[b]; });
        double sum = 0;
        std::vector<double> gw(K);
        for (int r = 0; r < K; ++r) sum += sig[order[r]];
        for (int r = 0; r < K; ++r) gw[r] = sig[order[r]] / (sum + 1e-20) * 8.0;
        int bad = 0;
        for (int r = 0; r < K; ++r)
            if (ids[r] != order[r] || std::fabs((double)wts[r] - gw[r]) > 1e-5) ++bad;
        if (bad) {
            std::printf("    gpu ids:");
            for (int r = 0; r < K; ++r) std::printf(" %d", ids[r]);
            std::printf("\n    gold ids:");
            for (int r = 0; r < K; ++r) std::printf(" %d", order[r]);
            std::printf("\n");
        }
        if (bad) ++failures;
        double mw = 0;
        for (int r = 0; r < K; ++r) mw = std::max(mw, std::fabs((double)wts[r] - gw[r]));
        std::printf("  router tok=%3d: ids %s, weights max|d|=%.2e %s\n", tok, bad ? "MISMATCH" : "exact-order", mw, bad ? "FAIL" : "OK");
    }
    free_router(&rw);
    dense_plan_free(plan);
    return failures == 0 ? 0 : 1;
}

// the embedding dequant (IQ4_XS) against a values file dumped from ggml's own
// dequantize_row_iq4xs: "--embd-test <binary-f32-dump>" or self-check (nz statistics).
int embd_test(const strata::inkling2::Pack& pack, const char* dump) {
    std::vector<float> emb;
    std::string err;
    if (!pack.embedding_f32(emb, err)) { std::fprintf(stderr, "embd: %s\n", err.c_str()); return 2; }
    const size_t E = pack.geo().n_embd;
    auto row = [&](size_t r) { return emb.data() + r * E; };
    size_t nz = 0;
    float mx = 0.f;
    for (float v : emb) { nz += v != 0.f; mx = std::max(mx, std::fabs(v)); }
    std::printf("  embedding: %zu rows, nz fraction %.4f, max|v| %.3f\n", emb.size() / E, (double)nz / emb.size(), mx);
    std::printf("  row 0 first8:");
    for (int i = 0; i < 8; ++i) std::printf(" %.4f", row(0)[i]);
    std::printf("\n");
    if (!dump) return 0;
    FILE* f = fopen(dump, "rb");
    if (!f) { std::fprintf(stderr, "open %s\n", dump); return 2; }
    std::vector<float> ref;
    float v;
    while (fread(&v, 4, 1, f) == 1) ref.push_back(v);
    fclose(f);
    if (ref.size() > emb.size() || ref.size() % E != 0) { std::fprintf(stderr, "dump size %zu not a row multiple\n", ref.size()); return 2; }
    double maxd = 0;
    for (size_t i = 0; i < ref.size(); ++i) maxd = std::max(maxd, (double)std::fabs(emb[i] - ref[i]));
    std::printf("  vs ggml dump: max|d| = %.3e over %zu values (%zu rows)\n", maxd, ref.size(), ref.size() / E);
    return maxd == 0.0 ? 0 : 1;
}

// slice 5a: walk-plan validation - the 48 visits with buffer roles, blocks, banks
int plan_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    const auto plan = walk_plan(pack.geo());
    int bad = 0;
    std::printf("  visits: %zu\\n", plan.size());
    for (size_t i = 0; i < plan.size(); ++i) {
        const VisitStep& s = plan[i];
        if (i < 6) {   // prelude: pass 0, no msgs, hid chains X0->H0/H1
            if (s.pass_ != 0 || s.msgs) ++bad;
        }
        if (i == 0 && s.hid_buf != ForwardState::X0) ++bad;
        // the pack's visit order: [0..5] then loop 6..17 x3 passes (v6..v41), then coda 18..23 (v42..v47)
        if (i == 5 && s.out_buf != ForwardState::PRE) ++bad;              // before L6 p0
        if (i == 11 && s.out_buf != ForwardState::I12A) ++bad;            // before L12 p0
        if (i == 17 && s.out_buf != ForwardState::BANK) ++bad;            // before L6 p1
        if (i == 23 && s.out_buf != ForwardState::I12B) ++bad;            // before L12 p1
        if (i == 29 && s.out_buf != ForwardState::BANK) ++bad;            // before L6 p2
        if (i == 35 && s.out_buf != ForwardState::I12A) ++bad;            // before L12 p2 (mid(2)=I12a)
        if (i == 41 && s.out_buf != ForwardState::I18) ++bad;             // before L18 (coda)
        if (i == 18 && !(s.msgs && s.bank[0] == ForwardState::I12A && s.bank[1] == ForwardState::BANK)) ++bad;
        if (i == 30 && !(s.msgs && s.bank[0] == ForwardState::I12B && s.bank[1] == ForwardState::BANK)) ++bad;
        if ((i == 18 || i == 30) && s.hid_buf != ForwardState::PRE) ++bad; // pass restart reads Pre (Unsloth runtime rule, see walk_plan)
        if ((i == 18 || i == 30) && s.n_blocks != 1) ++bad;                // [X0]
        if (i == 6 && s.n_blocks != 1) ++bad;                              // after boundary 6: [X0]
        if ((i == 12 || i == 24 || i == 36) && s.n_blocks != 2) ++bad;     // [X0, Pre]
        if (i == 42 && s.n_blocks != 3) ++bad;                             // [X0, Pre, in12]
        if (i == 47 && s.n_blocks != 4) ++bad;                             // + I18
    }
    std::printf("  plan invariants: %d violations %s\n", bad, bad ? "FAIL" : "OK");
    for (size_t i : {0, 5, 6, 11, 12, 17, 18, 23, 29, 30, 35, 41, 42, 47}) {
        const VisitStep& s = plan[i];
        std::printf("    v%2zu L%-2d p%d hid=%d out=%d nblk=%d msgs=%d bank=%d/%d\n",
                    i, s.layer, s.pass_, s.hid_buf, s.out_buf, s.n_blocks, (int)s.msgs, s.bank[0], s.bank[1]);
    }
    return bad == 0 ? 0 : 1;
}

// slice 4: the head - final RMS norm (output_norm) over a state, Q8_0 of it, the NVFP4
// unembedding GEMV over output.weight [201024, 2304] (36-B blocks, sidecar 1.0) and the
// final logit softcap v = 30*tanh(v/30); vs a CPU double gold. Reports the top-1 token.
int head_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    std::string err;
    const int E = pack.geo().n_embd;
    const long NVO = 201024;
    std::vector<float> embd;
    if (!pack.embedding_f32(embd, err)) { std::fprintf(stderr, "embd: %s\n", err.c_str()); return 2; }
    std::vector<float> state(embd.data() + 42 * E, embd.data() + 43 * E);   // token 42's row as the stand-in state
    const std::vector<float> h_norm_v = f32_of(pack, "output_norm.weight");
    const float* h_norm = h_norm_v.data();
    // rms norm + q8_0
    std::vector<float> normed(E);
    {
        double ms = 0;
        for (int i = 0; i < E; ++i) ms += (double)state[i] * state[i];
        const double inv = 1.0 / std::sqrt(ms / E + (double)pack.geo().rms_eps);
        for (int i = 0; i < E; ++i) normed[i] = (float)(state[i] * inv * h_norm[i]);
    }
    struct Q8B { uint16_t d; int8_t qs[32]; };
    std::vector<Q8B> xq(E / 32);
    for (int b = 0; b < E / 32; ++b) {
        float am = 0;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(normed[(size_t)b * 32 + i]));
        const float sc = am > 0 ? am / 127.f : 0.f;
        __half hh = __float2half(sc); xq[b].d = *(uint16_t*)&hh;
        const float scf = __half2float(hh);
        for (int i = 0; i < 32; ++i) xq[b].qs[i] = (int8_t)std::lround(normed[(size_t)b * 32 + i] / scf);
    }
    // GPU: the head is Q4_K in the pack (144-B blocks of 256: d, dmin, scales[12], qs[128]) -
    // discovered the hard way (the 0.5625 B/elem fit BOTH Q4_K and NVFP4; the decode said Q4_K).
    // Host-decode Q4_K rows to f32, upload bf16, one Gemm, softcap.
    auto f16_round_bits = [](unsigned u) {
        __half h; std::memcpy(&h, &u, 2);
        return __half2float(h);
    };
    const uint8_t* head_raw = (const uint8_t*)pack.dense_data(*pack.find("output.weight"));
    auto sm_k4 = [](int i, const uint8_t* q, uint8_t* sc, uint8_t* m) {
        if (i < 4) { *sc = q[i] & 63; *m = q[i] >> 4; }
        else { *sc = (q[i + 4] & 15) | ((q[i - 4] >> 6) << 4); *m = (q[i + 4] >> 4) | ((q[i - 0] >> 6) << 4); }
    };
    std::vector<uint16_t> w_bf((size_t)NVO * E);
    {
        std::vector<float> row(E);
        for (long n = 0; n < 4 || n < 1; ++n) {}   // (rows decoded in chunks below)
        constexpr int CHUNK = 8192;
        for (long r0 = 0; r0 < NVO; r0 += CHUNK) {
            const long r1 = std::min(NVO, r0 + CHUNK);
            for (long n = r0; n < r1; ++n) {
                const uint8_t* blk = head_raw + (size_t)n * 9 * 144;
                const float d = f16_round_bits(blk[0] | (blk[1] << 8));
                const float dmin = f16_round_bits(blk[2] | (blk[3] << 8));
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    sm_k4(is + 0, scales, &sc, &m);
                    const float d1 = d * sc, m1 = dmin * m;
                    sm_k4(is + 1, scales, &sc, &m);
                    const float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) row[j + l] = d1 * (qs[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) row[j + 32 + l] = d2 * (qs[l] >> 4) - m2;
                    qs += 32; is += 2;
                }
                for (int i = 0; i < E; ++i) w_bf[(size_t)n * E + i] = bk::bf16_from_f32(row[i]);
            }
        }
    }
    uint16_t *d_w, *d_x;
    float* d_log;
    cudaMalloc(&d_w, w_bf.size() * 2); cudaMemcpy(d_w, w_bf.data(), w_bf.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_x, E * 2);
    {
        std::vector<uint16_t> xb(E);
        for (int i = 0; i < E; ++i) xb[i] = bk::bf16_from_f32(normed[i]);
        cudaMemcpy(d_x, xb.data(), E * 2, cudaMemcpyHostToDevice);
    }
    cudaMalloc(&d_log, NVO * 4);
    DensePlan* plan = dense_plan_create(nullptr, err);
    if (!plan) { std::fprintf(stderr, "plan: %s\n", err.c_str()); return 2; }
    dense_gemm_bf16(plan, d_x, d_w, d_log, 1, NVO, E);
    softcap30<<<(int)((NVO + 255) / 256), 256>>>(d_log, (int)NVO);
    cudaDeviceSynchronize();
    std::vector<float> logits(NVO);
    cudaMemcpy(logits.data(), d_log, NVO * 4, cudaMemcpyDeviceToHost);
    // gold: double over the same bf16 weights (host w_bf decoded value mirror)
    int top_g = 0, top_k = 0;
    double maxd = 0, g_max = -1e300;
    for (long n = 0; n < NVO; ++n) {
        double acc = 0;
        for (int i = 0; i < E; ++i)
            acc += (double)bk::f32_from_bf16(w_bf[(size_t)n * E + i]) * (double)bk::f32_from_bf16(bk::bf16_from_f32(normed[i]));
        double gold = 30.0 * std::tanh(acc / 30.0);
        if (n == 0 || gold > g_max) { g_max = gold; top_g = (int)n; }
        if (logits[n] > logits[top_k]) top_k = (int)n;
        maxd = std::max(maxd, std::fabs((double)logits[n] - gold));
    }
    const bool bad = maxd > 2e-4 || top_g != top_k;
    std::printf("  head(Q4_K): top-1 gpu=%d gold=%d %s, logits max|d|=%.2e over %ld vocab %s\n",
                top_k, top_g, top_g == top_k ? "match" : "MISMATCH", maxd, NVO, bad ? "FAIL" : "OK");
    dense_plan_free(plan);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_log);
    return bad ? 1 : 0;
}

}  // namespace

// reference-q2kxl-singlestep.json quick view (lead's parity target): counts and the first
// generated top-1. The full gate compares once the MoE/head slices land.
int ref_info(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "open %s\n", path); return 2; }
    std::string j;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    j.resize(n);
    if (fread(j.data(), 1, n, f) != (size_t)n) { fclose(f); return 2; }
    fclose(f);
    auto count_ids = [&](const char* key) {
        const size_t k = j.find(std::string("\"") + key + "\"");
        if (k == std::string::npos) return -1;
        const size_t start = j.find('[', k);
        int c = 0;
        bool in = false;
        for (size_t i = start; i < j.size() && j[i] != ']'; ++i) {
            if (isdigit(j[i])) in = true;
            else if (in) { ++c; in = false; }
        }
        return c;
    };
    std::printf("reference: %s\n  plain ids: %d, templated ids: %d\n", path,
                count_ids("prompt_token_ids_plain"), count_ids("prompt_token_ids_templated"));
    const size_t c0 = j.find("\"top_logprobs\"");
    if (c0 != std::string::npos) {
        const size_t id0 = j.find("\"id\"", c0);
        const size_t lp0 = j.find("\"logprob\"", id0);
        std::printf("  first generated top-1: id %s logprob %s\n",
                    j.substr(id0 + 5, 8).c_str(), j.substr(lp0 + 10, 14).c_str());
    }
    std::printf("  gate: walk-forward over templated ids -> top-1 == reference, KL over top-20\n");
    return 0;
}

// the host Q8_1 mirror against kernels::native_quantize_q8_1 on a real embedding row
int q8_test(const strata::inkling2::Pack& pack, int token) {
    using namespace strata::inkling2;
    std::string err;
    const int E = pack.geo().n_embd;
    std::vector<float> embd;
    if (!pack.embedding_f32(embd, err)) { std::fprintf(stderr, "embd: %s\n", err.c_str()); return 2; }
    const float* x = embd.data() + (size_t)token * E;
    const std::vector<float> norm = f32_of(pack, "blk.0.attn_norm.weight");
    float* dx; uint8_t* dq; float* dn; float* dnorm;
    cudaMalloc(&dx, E * 4); cudaMemcpy(dx, x, E * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dnorm, E * 4); cudaMemcpy(dnorm, norm.data(), E * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dn, E * 4);
    cudaMalloc(&dq, strata::kernels::native_q8_1_bytes(E));
    cudaStream_t st; cudaStreamCreate(&st);
    forward_norm_rows(dx, 1, dnorm, dn, nullptr, E, pack.geo().rms_eps, st);
    strata::kernels::native_quantize_q8_1(dn, dq, E, 1, st);
    cudaStreamSynchronize(st);
    std::vector<float> hn(E);
    cudaMemcpy(hn.data(), dn, E * 4, cudaMemcpyDeviceToHost);
    std::vector<uint8_t> hq(strata::kernels::native_q8_1_bytes(E));
    cudaMemcpy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost);
    double ms = 0; for (int i = 0; i < E; ++i) ms += (double)x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ms / E + (double)pack.geo().rms_eps);
    std::vector<double> row(E), hnv(E);
    for (int i = 0; i < E; ++i) { row[i] = (double)(float)(x[i] * inv * norm[i]); hnv[i] = hn[i]; }
    const std::vector<double> mine = q81(row), mine_gpu = q81(hnv);
    double maxn = 0; int ndiff = 0, ndiff_gpu = 0; double maxrel = 0;
    for (int i = 0; i < E; ++i) maxn = std::max(maxn, std::fabs(row[i] - hnv[i]) / (1.0 + std::fabs(row[i])));
    for (int b = 0; b < E / 32; ++b) {
        const uint8_t* blk = hq.data() + b * 36;
        const float d = f32_from_f16_bits(blk[0] | (blk[1] << 8));
        for (int j = 0; j < 32; ++j) {
            const double gpu = (double)d * (double)(int8_t)blk[4 + j];
            if (gpu != mine[b * 32 + j]) ndiff++;
            if (gpu != mine_gpu[b * 32 + j]) ndiff_gpu++;
            maxrel = std::max(maxrel, std::fabs(gpu - mine_gpu[b * 32 + j]) / (d > 0 ? d : 1.0));
        }
    }
    double amax = 0; for (int i = 0; i < E; ++i) amax = std::max(amax, std::fabs(row[i]));
    std::printf("  q8_1 mirror tok %d: norm row max|d| %.2e (row amax %.3f) | quantized elements differing: vs host-normed %d, vs gpu-normed %d, max|d|/step %.2e %s\n", token, maxn, amax, ndiff, ndiff_gpu, maxrel, (ndiff_gpu || maxn > 1e-5) ? "FAIL" : "OK");
    cudaFree(dx); cudaFree(dq); cudaFree(dn); cudaFree(dnorm); cudaStreamDestroy(st);
    return (ndiff_gpu || maxn > 1e-5) ? 1 : 0;
}

// 5b-2: the depth mix kernel against a host double (the reference's mix(): normalized states,
// scores (q . s_norm)/sqrt(E), softmax, weighted sum of the normalized states). Three states
// (real embedding rows), one and three queries (real res_query rows of layers 1 and 5).
int mix_test(const strata::inkling2::Pack& pack) {
    using namespace strata::inkling2;
    std::string err;
    const int E = pack.geo().n_embd;
    std::vector<float> embd;
    if (!pack.embedding_f32(embd, err)) { std::fprintf(stderr, "embd: %s\n", err.c_str()); return 2; }
    int failures = 0;
    // 2..5 states (the chain's mixes: 2 = messages, 3 = attention input at v1/v6, 4 = FFN input
    // from v12, 5 = the output mix), queries from layers 1 (one row) and 5 (three rows)
    for (int n_states : {2, 3, 4, 5}) for (int layer : {1, 5}) {
        const std::vector<float> q = f32_of(pack, "blk." + std::to_string(layer) + ".attn_res_query.weight");
        const int nq = (int)q.size() / E;
        float *ds[5], *dq, *dout, *dscratch;
        for (int i = 0; i < n_states; ++i) { cudaMalloc(&ds[i], E * 4); cudaMemcpy(ds[i], embd.data() + (size_t)(42 + 7 * i) * E, E * 4, cudaMemcpyHostToDevice); }
        cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dout, (size_t)nq * E * 4); cudaMalloc(&dscratch, mix_scratch_bytes(E)); cudaMemset(dscratch, 0, mix_scratch_bytes(E));
        const float* states[5] = {ds[0], ds[1], ds[2], ds[3], ds[4]};
        if (!forward_mix(states, n_states, dq, nq, dout, dscratch, E, 1e-6f, nullptr)) { std::printf("  mix: launch failed\n"); return 2; }
        cudaDeviceSynchronize();
        std::vector<float> out((size_t)nq * E);
        cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
        double maxrel = 0;
        for (int j = 0; j < nq; ++j) {
            std::vector<double> sn[5], sc(n_states);
            for (int i = 0; i < n_states; ++i) {
                double ms = 0; for (int c = 0; c < E; ++c) ms += (double)embd[(size_t)(42 + 7 * i) * E + c] * embd[(size_t)(42 + 7 * i) * E + c];
                const double inv = 1.0 / std::sqrt(ms / E + 1e-6);
                sn[i].resize(E); for (int c = 0; c < E; ++c) sn[i][c] = (double)embd[(size_t)(42 + 7 * i) * E + c] * inv;
            }
            double mx = -INFINITY;
            for (int i = 0; i < n_states; ++i) { double d = 0; for (int c = 0; c < E; ++c) d += sn[i][c] * (double)q[(size_t)j * E + c]; sc[i] = d / std::sqrt((double)E); mx = std::max(mx, sc[i]); }
            double sum = 0; for (int i = 0; i < n_states; ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
            double sumsq = 0;
            for (int c = 0; c < E; ++c) { double g = 0; for (int i = 0; i < n_states; ++i) g += sc[i] / sum * sn[i][c]; sumsq += g * g; }
            const double rms = std::sqrt(sumsq / E);
            for (int c = 0; c < E; ++c) { double g = 0; for (int i = 0; i < n_states; ++i) g += sc[i] / sum * sn[i][c]; maxrel = std::max(maxrel, std::fabs((double)out[(size_t)j * E + c] - g) / rms); }
        }
        std::printf("  mix %d states, %d queries (L%d): max|d|/rms %.2e %s\n", n_states, nq, layer, maxrel, maxrel > 1e-5 ? "FAIL" : "OK");
        if (maxrel > 1e-5) ++failures;
        for (int i = 0; i < n_states; ++i) cudaFree(ds[i]);
        cudaFree(dq); cudaFree(dout); cudaFree(dscratch);
    }
    return failures ? 1 : 0;
}

// 5b-2: the expert path, not circular: forward_moe (the resident blobs' grouped kernels) on k experts of a
// layer against gold.hpp's host double over the same blocks - the Q8_1 activation, the exact codes, SiTU, the
// activation as Q8_1 again, the per-expert scales from the blob tail, the router weights in order. The bar is
// 1e-3 of the output's rms: the kernels' arithmetic agrees to ~4e-7, and an h value that sits within the
// kernel's float rounding of a Q8 tie flips one code (one output, ~4e-5 of the rms) - measured on IQ3_XXS L20.
int moe2_test(const strata::inkling2::Pack& pack, int layer, int first_expert, int k) {
    using namespace strata::inkling2;
    namespace bk = strata::kernels;
    namespace gd = strata::inkling2::gold;
    std::string err;
    const int E = pack.geo().n_embd;
    const ExpertLayer& el = pack.experts()[(size_t)layer];
    const size_t bytes = 128ull * el.blob_bytes;
    uint8_t* d_blobs = nullptr;
    cudaMalloc(&d_blobs, bytes);
    cudaMemcpy(d_blobs, el.expert_blob(pack.experts_data(), 0), bytes, cudaMemcpyHostToDevice);
    bk::Ink2ExpertLayer ex{};
    if (!bk::ink2_expert_layer(&ex, d_blobs, el.blob_bytes, el.gu_type, el.d_type, E, gd::NFF)) { std::fprintf(stderr, "L%d: expert geometry\n", layer); return 2; }
    // a real input (token 42's embedding row), k experts in a spread order with growing weights
    std::vector<float> x(E);
    if (!pack.embedding_row_f32(42, x.data(), err)) { std::fprintf(stderr, "embd: %s\n", err.c_str()); return 2; }
    std::vector<int32_t> ids(k);
    std::vector<float> w(k);
    for (int e = 0; e < k; ++e) { ids[e] = (first_expert + 7 * e) % 128; w[e] = 0.25f * (e + 1); }
    float *d_x, *d_w, *d_out; int32_t* d_ids;
    cudaMalloc(&d_x, E * 4); cudaMemcpy(d_x, x.data(), E * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_ids, k * 4); cudaMemcpy(d_ids, ids.data(), k * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_w, k * 4); cudaMemcpy(d_w, w.data(), k * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_out, E * 4);
    MoeScratch* ms = moe_scratch_create(E, k, err);
    if (!ms) { std::fprintf(stderr, "scratch: %s\n", err.c_str()); return 2; }
    if (!forward_moe({ex, el.gu_type, el.d_type}, d_x, d_ids, d_w, k, d_out, ms, nullptr, err)) { std::fprintf(stderr, "moe: %s\n", err.c_str()); return 2; }
    if (cudaDeviceSynchronize() != cudaSuccess) { std::fprintf(stderr, "moe: %s\n", cudaGetErrorString(cudaGetLastError())); return 2; }
    std::vector<float> out(E);
    cudaMemcpy(out.data(), d_out, E * 4, cudaMemcpyDeviceToHost);
    // gold in double: the kernels' arithmetic emulated (gold.hpp) over the same Q8_1 input
    gd::Row xr(E);
    for (int i = 0; i < E; ++i) xr[i] = x[i];
    const gd::Q81Row xq = gd::q81s(xr, false);
    gd::Row gold(E, 0.0), eo;
    for (int e = 0; e < k; ++e) {
        gd::expert_gold(pack, layer, ids[e], xq, eo, false);
        for (int i = 0; i < E; ++i) gold[i] += (double)w[e] * eo[i];
    }
    double maxrel = 0, sumsq = 0;
    for (int n = 0; n < E; ++n) { sumsq += gold[n] * gold[n]; maxrel = std::max(maxrel, std::fabs((double)out[n] - gold[n])); }
    const double rms = std::sqrt(sumsq / E);
    maxrel /= rms;
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DEBUG", "STRATA_INKLING_MOE_DEBUG")) {
        // per stage for expert 0: the quantized input as the kernel made it, h, and h as Q8_1
        std::vector<uint8_t> xq8(bk::native_q8_1_bytes(E));
        cudaMemcpy(xq8.data(), ms->x_q8, xq8.size(), cudaMemcpyDeviceToHost);
        double xd = 0, xrms = 0;
        auto q8v = [](const std::vector<uint8_t>& buf, int j) {
            return (double)__half2float(__ushort_as_half(*(const uint16_t*)(buf.data() + j / 32 * 36))) * (double)((const int8_t*)(buf.data() + j / 32 * 36 + 4))[j % 32];
        };
        for (int j = 0; j < E; ++j) { xd = std::max(xd, std::fabs(q8v(xq8, j) - xq.v[j])); xrms += xq.v[j] * xq.v[j]; }
        std::vector<float> hg(gd::NFF);
        cudaMemcpy(hg.data(), ms->h, gd::NFF * 4, cudaMemcpyDeviceToHost);
        gd::ExpertRef wref = gd::expert_weights(pack, layer, ids[0]);
        if (gd::detail::block_bytes(el.gu_type) == 0) {   // K-quant gu: fill wgu via ggml's dequantization
            wref.wgu.resize((size_t)2 * gd::NFF * E);
            const uint8_t* blob = pack.experts()[(size_t)layer].expert_blob(pack.experts_data(), ids[0]);
            ggml_get_type_traits((ggml_type)el.gu_type)->to_float(blob, wref.wgu.data(), (int64_t)wref.wgu.size());
        }
        gd::Row hg_gold = gd::expert_h(pack, layer, ids[0], wref, xq, false);
        double hd = 0, hrms = 0, hrel = 0;
        for (int i = 0; i < gd::NFF; ++i) { hd = std::max(hd, std::fabs((double)hg[i] - hg_gold[i])); hrms += hg_gold[i] * hg_gold[i]; hrel = std::max(hrel, std::fabs((double)hg[i] - hg_gold[i]) / (std::fabs(hg_gold[i]) + 1e-6)); }
        std::vector<uint8_t> hq8(bk::native_q8_1_bytes(gd::NFF, k));
        cudaMemcpy(hq8.data(), ms->h_q8, hq8.size(), cudaMemcpyDeviceToHost);
        const gd::Q81Row hq_gold = gd::q81s(hg_gold, false);
        double qd = 0;
        for (int j = 0; j < gd::NFF; ++j) qd = std::max(qd, std::fabs(q8v(hq8, j) - hq_gold.v[j]));
        std::printf("    L%d e%d: x q8 max|d| %.2e (rms %.3f) | h max|d| %.2e max rel %.2e (rms %.3f) first %.5f vs %.5f | h q8 max|d| %.2e\n",
                    layer, ids[0], xd, std::sqrt(xrms / E), hd, hrel, std::sqrt(hrms / gd::NFF), hg[0], hg_gold[0], qd);
        // the down isolated: the kernel's down over the (matching) h vs the gold's exact down
        {
            gd::ExpertRef wref2 = gd::expert_weights(pack, layer, ids[0]);
            wref2.wgu.resize((size_t)2 * gd::NFF * E);          // expert_h's exact branch needs wgu
            {
                const uint8_t* blob = pack.experts()[(size_t)layer].expert_blob(pack.experts_data(), ids[0]);
                ggml_get_type_traits((ggml_type)el.gu_type)->to_float(blob, wref2.wgu.data(), (int64_t)wref2.wgu.size());
            }
            const gd::Row hgold = gd::expert_h(pack, layer, ids[0], wref2, xq, false);
            const gd::Q81Row hq_ref = gd::q81s(hgold, false);
            // rerun the down kernel on the exact-quantized h (ms->h_q8 is the kernel's own, which matched bit-exact)
            float* d_hq_ref; cudaMalloc(&d_hq_ref, bk::native_q8_1_bytes(gd::NFF));
            std::vector<uint8_t> hq_ref_bytes(bk::native_q8_1_bytes(gd::NFF));
            for (int b = 0; b < gd::NFF / 32; ++b) {
                const __half d16h = __float2half((float)hq_ref.d16[b]);
                const uint16_t d16 = *(const uint16_t*)&d16h;
                std::memcpy(hq_ref_bytes.data() + b * 36, &d16, 2);
                const __half s16h = __float2half((float)hq_ref.s[b]);
                const uint16_t s16 = *(const uint16_t*)&s16h;
                std::memcpy(hq_ref_bytes.data() + b * 36 + 2, &s16, 2);
                std::memcpy(hq_ref_bytes.data() + b * 36 + 4, hq_ref.q.data() + b * 32, 32);
            }
            cudaMemcpyAsync(d_hq_ref, hq_ref_bytes.data(), hq_ref_bytes.size(), cudaMemcpyHostToDevice, 0);
            float* d_down_out; cudaMalloc(&d_down_out, E * 4);
            const float one = 1.0f;
            int32_t* d_id1; float* d_w1;
            cudaMalloc(&d_id1, 4); cudaMalloc(&d_w1, 4);
            cudaMemcpyAsync(d_id1, ids.data(), 4, cudaMemcpyHostToDevice, 0);
            cudaMemcpyAsync(d_w1, &one, 4, cudaMemcpyHostToDevice, 0);
            bk::Ink2ExpertLayer ex1{};
            bk::ink2_expert_layer(&ex1, d_blobs, el.blob_bytes, el.gu_type, el.d_type, E, gd::NFF);
            // the down kernel writes out = down . hq (unscaled? it applies s_down * w * y internally)
            bk::ink2_moe_down(el.d_type, ex1, d_id1, d_w1, 1, d_hq_ref, d_down_out, E, gd::NFF, nullptr);
            cudaStreamSynchronize(0);
            std::vector<float> dout(E);
            cudaMemcpy(dout.data(), d_down_out, E * 4, cudaMemcpyDeviceToHost);
            const gd::Row dgold = gd::expert_down(wref2, hq_ref, false);
            double dnum = 0, dden = 0;
            for (int i = 0; i < E; ++i) { const double d = (double)dout[i] - dgold[i]; dnum += d * d; dden += dgold[i] * dgold[i]; }
            std::printf("    L%d e%d down-only: |kernel-gold|/rms %.2e (rms %.4f) %s\n",
                        layer, ids[0], std::sqrt(dnum / std::max(dden, 1e-30)), std::sqrt(dden / E),
                        dnum / std::max(dden, 1e-30) > 1e-3 ? "FAIL" : "OK");
            cudaFree(d_hq_ref); cudaFree(d_down_out); cudaFree(d_id1); cudaFree(d_w1);
        }
    }
    std::printf("  moe2 L%d k=%d (gu type %d, down type %d): max|d|/rms %.2e (gold rms %.4f) %s\n", layer, k, el.gu_type, el.d_type, maxrel, rms, maxrel > 1e-3 ? "FAIL" : "OK");
    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_out);
    moe_scratch_free(ms);
    return maxrel > 1e-3 ? 1 : 0;
}

// 5b-2/5b-3: the whole model through forward_token - the chain test and the parity gate. The
// reference JSON (hwprune on the same Q2_K_XL file) holds the 39 templated prompt ids, the first
// generated token (200001) and 48 generated positions with their top-20 logprobs. The prompt is fed
// token by token through the decode chain, then the reference's ids are fed (teacher forcing) and
// every position's top-1 compared with the reference's; the KL between our top-20 (from the logits)
// and the reference's top-20 is reported. --chain-test <ref.json> [positions]: 0 positions = the
// prompt and the first generated token only.
namespace {

struct JRef {
    std::vector<int> prompt;
    std::vector<int> gen_ids;                       // [48] the reference's top-1 per position
    std::vector<std::vector<std::pair<int, float>>> gen_top;   // [48][<=20] (id, logprob)
};

// a minimal JSON reader for the reference file: objects, arrays, numbers, strings, bools, null
struct JR {
    const char* p;
    void ws() { while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r' || *p == ',') ++p; }
    bool lit(const char* s) { return !strncmp(p, s, strlen(s)) ? (p += strlen(s), true) : false; }
    std::string str() { std::string o; if (*p != '"') return o; ++p; while (*p && *p != '"') { if (*p == '\\' && p[1]) ++p; o.push_back(*p++); } ++p; return o; }
    double num() { char* e; double v = strtod(p, &e); p = e; return v; }
    void skip() {   // skip one value
        ws();
        if (*p == '"') { str(); return; }
        if (*p == '{' || *p == '[') { int d = 0; do { if (*p == '"') { str(); continue; } d += (*p == '{' || *p == '[') - (*p == '}' || *p == ']'); ++p; } while (d > 0); return; }
        if (lit("true") || lit("false") || lit("null")) return;
        num();
    }
    void ints(std::vector<int>& out) {   // at '[': an array of numbers
        ws(); if (*p != '[') return; ++p;
        for (;;) { ws(); if (*p == ']' || !*p) { ++p; return; } out.push_back((int)num()); }
    }
    // at '{': an object; cb(key) returns true when the value was consumed by the callback
    template <class F> void obj(F&& cb) {
        ws(); if (*p != '{') return; ++p;
        for (;;) {
            ws(); if (*p == '}' || !*p) { ++p; return; }
            const std::string k = str(); ws(); if (*p == ':') ++p; ws();
            if (!cb(k)) skip();
        }
    }
    // the top_logprobs array of one position: [{id, logprob, ...}, ...]
    void top(std::vector<std::pair<int, float>>& out) {
        ws(); if (*p != '[') return; ++p;
        for (;;) {
            ws(); if (*p == ']' || !*p) { ++p; return; }
            int id = 0; float lp = 0.f;
            obj([&](const std::string& k) { if (k == "id") { id = (int)num(); return true; } if (k == "logprob") { lp = (float)num(); return true; } return false; });
            out.emplace_back(id, lp);
        }
    }
};

bool load_reference(const char* path, JRef& r) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    std::string j;
    fseek(f, 0, SEEK_END); j.resize((size_t)ftell(f)); fseek(f, 0, SEEK_SET);
    const bool ok = fread(j.data(), 1, j.size(), f) == j.size();
    fclose(f);
    if (!ok) return false;
    JR jr{j.c_str()};
    jr.obj([&](const std::string& k) {
        if (k == "prompt_token_ids_templated") { jr.ints(r.prompt); return true; }
        if (k == "content_logprobs") {
            jr.ws();
            if (*jr.p != '[') return true; ++jr.p;
            for (;;) {
                jr.ws(); if (*jr.p == ']' || !*jr.p) { ++jr.p; break; }
                int id = 0; std::vector<std::pair<int, float>> tp;
                jr.obj([&](const std::string& kk) {
                    if (kk == "id") { id = (int)jr.num(); return true; }
                    if (kk == "top_logprobs") { jr.top(tp); return true; }
                    return false; });
                r.gen_ids.push_back(id); r.gen_top.push_back(tp);
            }
            return true;
        }
        return false;
    });
    return !r.prompt.empty() && !r.gen_ids.empty();
}

}  // namespace

int chain_test(const strata::inkling2::Pack& pack, const char* ref_path, int positions) {
    using namespace strata::inkling2;
    std::string err;
    JRef ref;
    if (!load_reference(ref_path, ref)) { std::fprintf(stderr, "reference %s\n", ref_path); return 2; }
    std::printf("reference: %zu prompt ids, %zu generated positions; first generated id %d\n", ref.prompt.size(), ref.gen_ids.size(), ref.gen_ids[0]);
    Inkling2Model model;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.load(pack.dir(), nullptr, err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 2; }
    const auto t1 = std::chrono::steady_clock::now();
    size_t free_b = 0, total_b = 0; cudaMemGetInfo(&free_b, &total_b);
    std::printf("model loaded in %.1f s; VRAM used %.2f GiB of %.2f\n", std::chrono::duration<double>(t1 - t0).count(), (total_b - free_b) / 1073741824.0, total_b / 1073741824.0);
    const int vocab = pack.geo().n_vocab;
    ForwardState st;
    SessionConfig cfg; cfg.max_ctx = (int)ref.prompt.size() + (int)ref.gen_ids.size() + 8;
    if (!st.init(cfg, pack.geo(), err)) { std::fprintf(stderr, "state: %s\n", err.c_str()); return 2; }
    std::vector<float> logits((size_t)vocab);
    std::vector<int> top5(5);
    int failures = 0;
    auto topk = [&](std::vector<int>& out, int k) {
        out.clear();
        std::vector<int> idx(vocab); for (int i = 0; i < vocab; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        for (int i = 0; i < k; ++i) out.push_back(idx[i]);
    };
    auto finite = [&]() { for (int i = 0; i < vocab; ++i) if (!std::isfinite(logits[i])) return false; return true; };
    auto feed = [&](int tok, const char* what) {
        const auto a = std::chrono::steady_clock::now();
        if (!forward_token(model, st, tok, logits.data(), nullptr, err)) { std::fprintf(stderr, "forward (%s): %s\n", what, err.c_str()); exit(2); }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    // the prompt, one decode step per token
    double prompt_ms = 0;
    if (std::getenv("STRATA_INKLING_PREFILL")) {   // the chunked prompt path (M-P1); the gate is this chain
        const int CHUNK = INKLING2MINI_GETENV("STRATA_INKLING2MINI_CHUNK_SIZE", "STRATA_INKLING_CHUNK_SIZE") ? std::atoi(INKLING2MINI_GETENV("STRATA_INKLING2MINI_CHUNK_SIZE", "STRATA_INKLING_CHUNK_SIZE")) : 2048;   // the 32-page SWA ring holds 4096: T + 1023 <= 4096
        for (size_t i = 0; i < ref.prompt.size(); i += CHUNK) {
            const int n = (int)std::min<size_t>(CHUNK, ref.prompt.size() - i);
            const auto t0 = std::chrono::steady_clock::now();
            if (!forward_tokens(model, st, ref.prompt.data() + i, n, logits.data(), nullptr, err)) { std::fprintf(stderr, "forward_tokens: %s\n", err.c_str()); exit(2); }
            prompt_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    } else for (size_t i = 0; i < ref.prompt.size(); ++i) prompt_ms += feed(ref.prompt[i], "prompt");
    topk(top5, 5);
    if (!finite()) { std::printf("  after the prompt: NON-FINITE logits\n"); ++failures; }
    std::printf("  prompt: %zu tokens in %.0f ms (%.1f ms/token); top-5 after the last prompt token:", ref.prompt.size(), prompt_ms, prompt_ms / ref.prompt.size());
    for (int t : top5) std::printf(" %d", t);
    std::printf("\n  reference's first generated id: %d %s\n", ref.gen_ids[0], top5[0] == ref.gen_ids[0] ? "MATCH" : "MISMATCH");
    if (top5[0] != ref.gen_ids[0]) ++failures;
    // STRATA_INKLING_DUMP_LOGITS=<file>: every compared position's logits row [vocab] f32 (the prompt-end
    // one first), for tools/inkling2_compare_dumps.py against another engine's teacher-forced dump
    FILE* dumpf = nullptr;
    if (const char* dl = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DUMP_LOGITS", "STRATA_INKLING_DUMP_LOGITS")) dumpf = fopen(dl, "wb");
    auto dump_row = [&]() { if (dumpf) fwrite(logits.data(), 4, logits.size(), dumpf); };
    dump_row();
    // the prompt-end distribution against the reference's first entry: logprobs of its top-5 and the KL
    {
        double lse = -INFINITY;
        for (auto& [id, lp] : ref.gen_top[0]) { (void)lp; lse = std::max(lse, (double)logits[id]); }
        double sm = 0; for (auto& [id, lp] : ref.gen_top[0]) { (void)lp; sm += std::exp((double)logits[id] - lse); }
        double kl = 0, ps = 0;
        std::printf("  prompt-end vs reference entry 0:");
        for (size_t k = 0; k < ref.gen_top[0].size() && k < 5; ++k) {
            const auto& [id, lp] = ref.gen_top[0][k];
            std::printf(" %d(ref %.2f, ours %.2f)", id, lp, (double)logits[id] - lse - std::log(sm));
        }
        for (auto& [id, lp] : ref.gen_top[0]) { const double pr = std::exp((double)lp); ps += pr; kl += pr * ((double)lp - ((double)logits[id] - lse - std::log(sm))); }
        std::printf(" | KL(top-20) %.3f | ours top-5 logprob:", kl / ps);
        for (int t : top5) std::printf(" %d(%.2f)", t, (double)logits[t] - lse - std::log(sm));
        std::printf("\n");
    }
    // the generated positions, teacher-forced on the reference's ids: after feeding id[i] the
    // logits predict id[i+1] (the last position has no successor to compare)
    const int n_pos = positions < 0 ? 0 : std::min(positions, (int)ref.gen_ids.size() - 1);
    double gen_ms = 0; int matches = 0; double kl_sum = 0; int kl_n = 0; double kl_max = 0;
    for (int i = 0; i < n_pos; ++i) {
        gen_ms += feed(ref.gen_ids[i], "gen");
        topk(top5, 5);
        dump_row();
        const int want = ref.gen_ids[i + 1];
        const bool ok = top5[0] == want;
        matches += ok;
        // KL(ref || ours) over the reference's top-20: sum p_ref (log p_ref - log p_ours), with
        // p_ours from the logits restricted to the same ids (the tail is not in the file)
        double kl = 0, psum = 0;
        if (finite() && !ref.gen_top[i + 1].empty()) {
            double lse = -INFINITY;
            for (auto& [id, lp] : ref.gen_top[i + 1]) { (void)lp; lse = std::max(lse, (double)logits[id]); }
            double s = 0; for (auto& [id, lp] : ref.gen_top[i + 1]) { (void)lp; s += std::exp((double)logits[id] - lse); }
            for (auto& [id, lp] : ref.gen_top[i + 1]) { const double pr = std::exp((double)lp); psum += pr; kl += pr * ((double)lp - ((double)logits[id] - lse - std::log(s))); }
            kl /= psum; kl_sum += kl; ++kl_n; kl_max = std::max(kl_max, kl);
        }
        if (!ok) ++failures;
        std::printf("  pos %2d: fed %d -> top-1 %d (ref %d) %s | top-5:", i, ref.gen_ids[i], top5[0], want, ok ? "match" : "MISMATCH");
        for (int t : top5) std::printf(" %d", t);
        std::printf(" | ref top-5:"); for (size_t k = 0; k < ref.gen_top[i + 1].size() && k < 5; ++k) std::printf(" %d(%.2f)", ref.gen_top[i + 1][k].first, ref.gen_top[i + 1][k].second);
        std::printf(" | KL(top-20) %.3f%s\n", kl, std::isfinite(logits[0]) ? "" : " NON-FINITE");
    }
    if (dumpf) fclose(dumpf);
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_TIMING", "STRATA_INKLING_TIMING")) strata::inkling2::moe_timing_report(prompt_ms + gen_ms, (int)ref.prompt.size() + n_pos);
    std::printf("RESULT: chain %s - prompt top-1 %s, %d/%d generated top-1 match, KL mean %.3f max %.3f, %.1f ms/token (%d prompt, %d generated tokens)\n",
                failures ? "FAIL" : "OK", top5.empty() ? "?" : "see above", matches, n_pos, kl_n ? kl_sum / kl_n : 0.0, kl_max,
                (prompt_ms + gen_ms) / (ref.prompt.size() + n_pos), (int)ref.prompt.size(), n_pos);
    return failures ? 1 : 0;
}

// Decode speed at a long context: `ctx` tokens of the reference's prompt (cycled) fed one by one - the
// single-token path, so this is not a prefill benchmark - then `n` greedy decode tokens timed (the first
// token at a new split count captures its graph; only the timed window counts).

// ---- the T in [2..8] verify path's gates ----
// Gate 1/2: a solo forward_token baseline over the reference prompt (the greedy sequence + top-1
// logits), then forced dummy-draft verify rounds from a clean state: every row's argmax must equal the
// solo sequence EXACTLY (the Q8_1 decode class), the observed acceptance must equal the forced one, and
// the commits must leave the rings exactly as solo left them (the next round's rows prove it).
// Gate 3 (ctx_bench > 0): 64 graphed replays at T = 3/5/8 from a synthetic position (STRATA_INKLING
// _BENCH_SYNTH rules: the pages stay empty, the timings say nothing about quality).
int verify_small_test(const strata::inkling2::Pack& pack, const char* ref_path, int ctx_bench) {
    using namespace strata::inkling2;
    using clock = std::chrono::steady_clock;
    JRef ref;
    if (!load_reference(ref_path, ref)) { std::fprintf(stderr, "reference %s\n", ref_path); return 2; }
    std::string err;
    // the solo baseline runs the EAGER decode (the captured-token replay has the known separate
    // regression, and the baseline's bits must be the plain token path's anyway)
    setenv("STRATA_INKLING2MINI_LOOP_NO_GRAPH", "1", 1);
    Inkling2Model model;
    if (!model.load(pack.dir(), nullptr, err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 2; }
    const int vocab = pack.geo().n_vocab;
    const int P = (int) ref.prompt.size();
    const int G = 47;                       // the committed-token target of the verify rounds
    ForwardState st;
    SessionConfig cfg; cfg.max_ctx = P + G + 16;   // sized BEFORE init (the KV pools follow it)
    if (!st.init(cfg, pack.geo(), err)) { std::fprintf(stderr, "state: %s\n", err.c_str()); return 2; }
    std::vector<float> logits((size_t) vocab);
    auto argmax = [&]() { int best = 0; for (int i = 1; i < vocab; ++i) if (logits[i] > logits[best]) best = i; return best; };
    // ---- the solo baseline: the prompt, then G greedy steps ----
    // seq = the prompt + the greedy tail (the token sequence the verify rounds must reproduce);
    // pred[i] = the argmax after feeding seq[i] (the greedy prediction for position i+1).
    std::vector<int> seq((size_t)(P + G)), pred((size_t)(P + G), -1);
    std::vector<float> pred_val((size_t)(P + G), 0.f);   // the top-1 logit value at each position
    for (int i = 0; i < P; ++i) seq[(size_t) i] = ref.prompt[(size_t) i];
    {
        const auto t0 = clock::now();
        for (int i = 0; i < P + G; ++i) {
            if (!forward_token(model, st, seq[(size_t) i], logits.data(), nullptr, err)) { std::fprintf(stderr, "solo %d: %s\n", i, err.c_str()); return 2; }
            pred[(size_t) i] = argmax();
            pred_val[(size_t) i] = logits[pred[(size_t) i]];
            if (i + 1 < P + G) seq[(size_t) i + 1] = pred[(size_t) i];   // the greedy tail grows from the argmaxes
        }
        std::fprintf(stderr, "  [vsm] solo baseline: %d tokens, %.1f ms total\n", P + G,
                     std::chrono::duration<double, std::milli>(clock::now() - t0).count());
    }
    // ---- the verify rounds from a clean state: the prompt replayed solo, then the rounds over the
    // greedy tail (the production shape: the verify starts at the prompt's end) ----
    st.reset(nullptr);
    if (cudaStreamSynchronize(explicit_stream(nullptr)) != cudaSuccess) { std::fprintf(stderr, "verify reset sync\n"); return 2; }
    for (int i = 0; i < P; ++i)
        if (!forward_token(model, st, seq[(size_t) i], logits.data(), nullptr, err)) { std::fprintf(stderr, "replay %d: %s\n", i, err.c_str()); return 2; }
    static const int Tcycle[8] = {8, 5, 3, 8, 5, 8, 3, 8};
    static const int Acccycle[8] = {7, 4, 2, 0, 7, 3, 1, 5};
    int p = P, round = 0, committed = 0, mismatches = 0, acc_bad = 0;
    double maxdiff = 0.0;
    while (committed < G) {
        const int remaining = G - committed;
        int T = std::min(Tcycle[round % 8], remaining);
        if (T < 2) T = 2;                     // the 1-token tail: a T=2 round with forced acc 0
        int acc_want = std::min(Acccycle[round % 8], T - 1);
        if (acc_want > remaining - 1) acc_want = remaining - 1;
        std::vector<int> block((size_t) T);
        for (int k2 = 0; k2 < T; ++k2) {
            block[(size_t) k2] = seq[(size_t)(p + k2)];   // the greedy continuation
            if (k2 > acc_want) {                          // junk beyond the forced acceptance
                int junk = (seq[(size_t)(p + k2)] + 137 + k2 * 7919) % vocab;
                if (junk == seq[(size_t)(p + k2)]) junk = (junk + 1) % vocab;
                block[(size_t) k2] = junk;
            }
        }
        std::vector<float> lall((size_t) T * vocab);
        if (!forward_verify_small(model, st, block.data(), T, lall.data(), nullptr, err)) {
            std::fprintf(stderr, "verify_small round %d: %s\n", round, err.c_str()); return 2;
        }
        // the rows whose context is pure greedy tail: j = 0..acc_want (the junk draft at acc_want+1
        // conditions the later rows, so their logits have no solo counterpart)
        for (int j = 0; j <= acc_want; ++j) {
            int best = 0;
            const float* row = lall.data() + (size_t) j * vocab;
            for (int i = 1; i < vocab; ++i) if (row[i] > row[best]) best = i;
            const int want = pred[(size_t)(p + j)];
            if (best != want) {
                ++mismatches;
                std::fprintf(stderr, "  [vsm] MISMATCH round %d T %d row %d (pos %d): got %d (%.4f) want %d (%.4f)\n",
                             round, T, j, p + j, best, row[best], want, pred_val[(size_t)(p + j)]);
            } else {
                maxdiff = std::max(maxdiff, (double) std::fabs(row[best] - pred_val[(size_t)(p + j)]));
            }
        }
        int acc = 0;
        for (int k2 = 0; k2 < T - 1; ++k2) {
            int best = 0;
            const float* row = lall.data() + (size_t) k2 * vocab;
            for (int i = 1; i < vocab; ++i) if (row[i] > row[best]) best = i;
            if (best == block[(size_t) k2 + 1]) ++acc; else break;
        }
        if (acc != acc_want) {
            ++acc_bad;
            std::fprintf(stderr, "  [vsm] ACCEPTANCE round %d: %d != forced %d\n", round, acc, acc_want);
        }
        const float* taps = nullptr;
        if (!commit_verify_small(st, acc, &taps, nullptr, err)) { std::fprintf(stderr, "verify commit: %s\n", err.c_str()); return 2; }
        committed += acc + 1;
        p += acc + 1;
        ++round;
    }
    const bool pass = mismatches == 0 && acc_bad == 0 && committed == G;
    std::printf("VERIFY-SMALL %s: rounds %d, committed %d/%d, argmax mismatches %d, acceptance mismatches %d, max|d_top1| %.6g\n",
                pass ? "PASS" : "FAIL", round, committed, G, mismatches, acc_bad, maxdiff);
    int rc = pass ? 0 : 1;
    // ---- Gate 3: the timing (synthetic positions, STRATA_INKLING_BENCH_SYNTH rules: empty pages) ----
    if (ctx_bench > 0) {
        ForwardState st2;
        SessionConfig cfg2; cfg2.max_ctx = ctx_bench + 16;
        if (!st2.init(cfg2, pack.geo(), err)) { std::fprintf(stderr, "state2: %s\n", err.c_str()); return 2; }
        std::vector<int> block(8);
        for (int k2 = 0; k2 < 8; ++k2) block[(size_t) k2] = 1000 + k2 * 13;
        std::vector<float> lall(8 * (size_t) vocab);
        for (int T : {3, 5, 8}) {
            for (int ctx : {39, ctx_bench}) {
                st2.pos = ctx;
                std::vector<double> ms;
                for (int i = 0; i < 64; ++i) {
                    const auto t0 = clock::now();
                    if (!forward_verify_small(model, st2, block.data(), T, lall.data(), nullptr, err)) {
                        std::fprintf(stderr, "verify bench T %d: %s\n", T, err.c_str()); return 2;
                    }
                    ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - t0).count());
                }
                std::vector<double> s(ms); std::sort(s.begin(), s.end());
                std::printf("VERIFY-TIMING T=%d ctx=%d: median %.2f ms, min %.2f ms\n", T, ctx, s[s.size() / 2], s[0]);
            }
        }
    }
    return rc;
}

// ---- Part 2.5: the EMA auto-solo guard ----
struct DFlashAutoSolo {
    bool on = false;
    float solo_rate = 0.f;      // the solo tok/ms the boot feed measured
    float ema = 0.f;
    int below = 0, cooldown = 0;
    bool solo_round() { return cooldown > 0; }
    void end_round(double tok_per_ms) {
        if (cooldown > 0) { --cooldown; if (cooldown == 0) below = 0; return; }
        ema = 0.2f * (float) tok_per_ms + 0.8f * ema;
        if (ema < solo_rate * 1.02f) { if (++below >= 4) { cooldown = 16; below = 0; } }
        else below = 0;
    }
};

int decode_bench(const strata::inkling2::Pack& pack, const char* ref_path, int ctx, int n) {    using namespace strata::inkling2;
    using clock = std::chrono::steady_clock;
    JRef ref;
    if (!load_reference(ref_path, ref)) { std::fprintf(stderr, "reference %s\n", ref_path); return 2; }
    std::string err;
    Inkling2Model model;
    auto t0 = clock::now();
    if (!model.load(pack.dir(), nullptr, err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 2; }
    const double load_s = std::chrono::duration<double>(clock::now() - t0).count();
    const int vocab = pack.geo().n_vocab;
    ForwardState st;
    SessionConfig cfg; cfg.max_ctx = ctx + n + 8;
    if (!st.init(cfg, pack.geo(), err)) { std::fprintf(stderr, "state: %s\n", err.c_str()); return 2; }
    std::vector<float> logits((size_t)vocab);
    auto argmax = [&]() { int best = 0; for (int i = 1; i < vocab; ++i) if (logits[i] > logits[best]) best = i; return best; };
    t0 = clock::now();
    int tok = ref.prompt[0];
    // STRATA_INKLING_BENCH_SYNTH: a SPEED probe at a long context - no feed; the position is set and the KV pages
    // stay as init left them (all zero), so the decode visits the same number of tokens over the same empty
    // bytes. Nothing here says anything about quality, and the feed time printed is meaningless.
    const char* synth = INKLING2MINI_GETENV("STRATA_INKLING2MINI_BENCH_SYNTH", "STRATA_INKLING_BENCH_SYNTH");
    const bool prefill = std::getenv("STRATA_INKLING_PREFILL") != nullptr;
    // STRATA_INKLING_DFLASH=1 + STRATA_INKLING_DFLASH_DIR=<dflash2 pack>: the DFlash2 block
    // drafter (its own encoder over the visit taps, the selector lattice, the CPU greedy walk).
    // Takes precedence over STRATA_INKLING_DRAFT when both are set.
    const char* dflash_dir = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_DIR", "STRATA_INKLING_DFLASH_DIR");
    const bool use_dflash = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH", "STRATA_INKLING_DFLASH") != nullptr && dflash_dir != nullptr;
    strata::inkling2::DFlash2Drafter dft;
    if (use_dflash) {
        if (!dft.load(dflash_dir, err)) { std::fprintf(stderr, "dflash2 load: %s\n", err.c_str()); return 2; }
        if (!dft.attach(&model, cfg.max_ctx, err)) { std::fprintf(stderr, "dflash2 attach: %s\n", err.c_str()); return 2; }
    }
    const ForwardHooks* dflash_hooks = use_dflash ? &dft.hooks() : nullptr;
    // Part 2.5: the sampled-verify controls (greedy temp=0 stays bit-identical to the gates)
    const float dflash_temp = [] {
        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_TEMP", "STRATA_INKLING_TEMP");
        return e ? (float) atof(e) : 0.0f;
    }();
    const bool auto_solo = INKLING2MINI_GETENV("STRATA_INKLING2MINI_AUTO_SOLO", "STRATA_INKLING_AUTO_SOLO") != nullptr;
    DFlashAutoSolo solo_guard;
    if (use_dflash) {
        dft.set_walk_temp(dflash_temp, 2026);   // the sampler's rng lives on the drafter now
        solo_guard.solo_rate = ctx > 0 ? (float) ctx : 1.f;   // refined by the feed below
    }
    if (synth) {
        st.pos = ctx; tok = 0;
    } else if (prefill) {
        const int CHUNK = 2048;   // the 32-page SWA ring holds 4096 slots: T + 1023 <= 4096; a slot
                                  // collision between p and p+2048 always lands after the last need
        std::vector<int> toks((size_t)CHUNK);
        for (int i = 0; i < ctx; i += CHUNK) {
            const int n = std::min(CHUNK, ctx - i);
            for (int j = 0; j < n; ++j) toks[(size_t)j] = ref.prompt[(size_t)(i + j) % ref.prompt.size()];
            if (!forward_tokens(model, st, toks.data(), n, logits.data(), nullptr, err, nullptr, dflash_hooks)) { std::fprintf(stderr, "forward_tokens: %s\n", err.c_str()); return 2; }
        }
        // the chunk computed the last feed token.s logits; argmax below picks it up
    } else for (int i = 0; i < ctx; ++i) {
        tok = ref.prompt[(size_t)i % ref.prompt.size()];
        if (!forward_token(model, st, tok, logits.data(), nullptr, err, dflash_hooks)) { std::fprintf(stderr, "feed %d: %s\n", i, err.c_str()); return 2; }
    }
    const double feed_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (!synth) tok = argmax();
    if (use_dflash && feed_ms > 0) solo_guard.solo_rate = (float) ((double) (synth ? 0 : ctx) / feed_ms);
    // STRATA_INKLING_DRAFT=K + STRATA_INKLING_DRAFT_DIR=<dspark pack>: the speculative decode with
    // the markov-context head's chain proposing K tokens, the target verifying in one chunked
    // forward. Speculative semantics: the output equals the greedy's token for token.
    const char* draft_dir = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DRAFT_DIR", "STRATA_INKLING_DRAFT_DIR");
    const int draft_k = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DRAFT", "STRATA_INKLING_DRAFT") ? std::atoi(INKLING2MINI_GETENV("STRATA_INKLING2MINI_DRAFT", "STRATA_INKLING_DRAFT")) : 0;
    strata::inkling2::DsparkWeights dw;
    uint16_t* dw1 = nullptr;
    float* dw2 = nullptr;
    float* dcols = nullptr;
    float* dw1prev = nullptr;
    float* dcbv = nullptr;
    int* dcbi = nullptr;
    int64_t* dprev = nullptr;
    float* dbase_zero = nullptr;
    if (!use_dflash && draft_dir && draft_k > 0) {
        if (!dw.load(draft_dir, err)) { std::fprintf(stderr, "dspark load: %s\n", err.c_str()); return 2; }
        const strata::inkling2::DsparkTensor* tw1 = dw.find("markov_w1.weight");
        const strata::inkling2::DsparkTensor* tw2 = dw.find("markov_w2.weight");
        if (!tw1 || !tw2) { std::fprintf(stderr, "dspark pack lacks the markov weights\n"); return 2; }
        const int64_t rank = (int64_t) tw1->dims[0];
        const int64_t nv = (int64_t) tw1->dims[1];
        if (hipMalloc((void**) &dw1, tw1->bytes) != hipSuccess) { std::fprintf(stderr, "w1 upload\n"); return 2; }
        if (hipMemcpy(dw1, dw.data(*tw1), tw1->bytes, hipMemcpyHostToDevice) != hipSuccess) { std::fprintf(stderr, "w1 copy\n"); return 2; }
        std::vector<uint16_t> w2raw((size_t) rank * nv);
        std::memcpy(w2raw.data(), dw.data(*tw2), tw2->bytes);
        std::vector<float> w2f((size_t) rank * nv);
        for (size_t q = 0; q < w2raw.size(); ++q) {
            uint32_t bits = (uint32_t) w2raw[q] << 16;
            std::memcpy(&w2f[q], &bits, 4);
        }
        if (hipMalloc((void**) &dw2, w2f.size() * 4) != hipSuccess) { std::fprintf(stderr, "w2 upload\n"); return 2; }
        if (hipMemcpy(dw2, w2f.data(), w2f.size() * 4, hipMemcpyHostToDevice) != hipSuccess) { std::fprintf(stderr, "w2 copy\n"); return 2; }
        // the chain's step kernels write the whole [block_drafts+1][vocab] tile: the one-row
        // allocation made them scribble ~5 MB past the end (the adjacent device allocations got
        // the chain's cols - the "target logits" the verify then read were the drafts' scores)
        // the chain's base: zeros (the pure markov head's proposals have no drafter-forward base);
        // the earlier nullptr base made the dot kernel read through null - the fault appeared or
        // not depending on what happened to be mapped at those addresses
        // the dot kernel indexes base like the cols tile: [block_drafts+1][vocab] per sequence
        if (hipMalloc((void**) &dbase_zero, (size_t)(draft_k + 2) * vocab * 4) != hipSuccess) { std::fprintf(stderr, "base alloc\n"); return 2; }
        if (hipMemset(dbase_zero, 0, (size_t)(draft_k + 2) * vocab * 4) != hipSuccess) { std::fprintf(stderr, "base zero\n"); return 2; }
        if (hipMalloc((void**) &dcols, (size_t)(draft_k + 2) * vocab * 4) != hipSuccess ||
            hipMalloc((void**) &dw1prev, (size_t) rank * 4) != hipSuccess ||
            hipMalloc((void**) &dcbv, (size_t)((vocab + 255) / 256) * 4) != hipSuccess ||
            hipMalloc((void**) &dcbi, (size_t)((vocab + 255) / 256) * 4) != hipSuccess ||
            hipMalloc((void**) &dprev, 8) != hipSuccess) { std::fprintf(stderr, "chain alloc\n"); return 2; }
        (void) dbase_zero;
        std::fprintf(stderr, "draft: the markov chain ready (K=%d, rank %lld, vocab %lld)\n", draft_k, (long long) rank, (long long) nv);
    }
    std::vector<double> per;
    per.reserve((size_t) n);
    std::vector<int> gen_tokens;
    gen_tokens.reserve((size_t) n);
    int di = 0;
    int draft_accepted = 0, draft_proposed = 0, draft_loops = 0;
    int slot_hits[8] = {0}, slot_seen[8] = {0};   // STRATA_INKLING_DFLASH_DIAG: per-slot acceptance
    while (di < n) {
        if (dft.attached() && !solo_guard.solo_round()) {
            // DFlash2: the drafter's lattice walk proposes up to block_size-1 drafts, the target
            // verifies the block in one batched forward; greedy argmax match (temp 0) or the
            // Leviathan rejection sampler (temp > 0), rewind to the confirmed prefix.
            const auto t1 = clock::now();
            int drafts[8];
            const auto td0 = clock::now();
            const int nd_full = dft.draft(tok, st.pos, drafts, err);
            const double draft_ms = std::chrono::duration<double, std::milli>(clock::now() - td0).count();
            if (nd_full <= 0) { std::fprintf(stderr, "dflash2 draft: %s\n", err.c_str()); return 2; }
            const int nd = std::min(nd_full, dft.last_k_verify());   // the survival truncation (T snaps to {3, 5, 8})
            std::vector<int> block((size_t) nd + 1);
            block[0] = tok;
            for (int k2 = 0; k2 < nd; ++k2) block[(size_t) k2 + 1] = drafts[k2];
            const int64_t pos_before = st.pos;
            std::vector<float> lall((size_t)(nd + 1) * vocab);
            const auto tv0 = clock::now();
            // the T in [2..8] verify path (the Q8_1 decode class, batched) is the default;
            // STRATA_INKLING_VERIFY_CHUNK=1 reverts to the chunked prefill verify
            static const bool verify_small = [] {
                const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_VERIFY_CHUNK", "STRATA_INKLING_VERIFY_CHUNK");
                return !e || e[0] != '1';
            }();
            bool vok;
            if (verify_small) {
                vok = forward_verify_small(model, st, block.data(), nd + 1, lall.data(), nullptr, err);
            } else {
                chunk_verify_shadow_arm(st);
                vok = forward_tokens(model, st, block.data(), nd + 1, logits.data(), nullptr, err, lall.data(), dflash_hooks);
            }
            if (!vok) {
                std::fprintf(stderr, "dflash verify: %s\n", err.c_str()); return 2;
            }
            const double verify_ms = std::chrono::duration<double, std::milli>(clock::now() - tv0).count();
            if (draft_loops < 3)
                std::fprintf(stderr, "  [dflash] round %d: draft %.1f ms, verify %.1f ms, %d drafts\n",
                             draft_loops + 1, draft_ms, verify_ms, nd);
            int acc = 0;
            if (dflash_temp > 0.f) {
                int bonus = -1;
                const int rc = dft.sampled_verify(lall.data(), vocab, vocab, nd, block, acc, bonus);
                if (rc < 0 || bonus < 0 || bonus >= vocab) { std::fprintf(stderr, "dflash2 sampler failed (rc %d bonus %d)\n", rc, bonus); return 2; }
                tok = bonus;   // the accepted drafts pushed below from block[1..acc]
            } else {
            for (int k2 = 0; k2 < nd; ++k2) {
                int best = 0;
                const float* row = lall.data() + (size_t) k2 * vocab;
                for (int v2 = 1; v2 < vocab; ++v2) if (row[v2] > row[best]) best = v2;
                if (draft_loops < 2) {   // the drafter-vs-target eyeball: the verify row's top-3 vs the draft
                    int b2 = 0, b3 = 0;
                    for (int v2 = 1; v2 < vocab; ++v2)
                        if (row[v2] > row[b2]) { b3 = b2; b2 = v2; }
                        else if (row[v2] > row[b3]) b3 = v2;
                    std::fprintf(stderr, "  [cmp] row %d: draft %d | target top3 %d (%.2f), %d (%.2f), %d (%.2f)\n",
                                 k2 + 1, block[(size_t) k2 + 1], best, row[best], b2, row[b2], b3, row[b3]);
                }
                if (best == block[(size_t) k2 + 1]) { ++acc; tok = block[(size_t) k2 + 1]; }
                else { tok = best; break; }
            }
            if (acc == nd) {
                int best = 0;
                const float* row = lall.data() + (size_t) nd * vocab;
                for (int v2 = 1; v2 < vocab; ++v2) if (row[v2] > row[best]) best = v2;
                tok = best;
            }
            }
            for (int k2 = 0; k2 < nd; ++k2) { ++slot_seen[k2]; if (acc > k2) ++slot_hits[k2]; }
            if (verify_small) {
                const float* taps = nullptr;
                if (!commit_verify_small(st, acc, &taps, nullptr, err)) { std::fprintf(stderr, "verify commit: %s\n", err.c_str()); return 2; }
                // all T rows: the draft's future window [pos0, pos0+7] reads the ring entries at the
                // not-yet-committed positions too (the old hooks' exact ring content; the rejected
                // positions are rewritten by the next round's ingest before they are read again)
                if (taps && !dft.ingest_taps(taps, nd + 1, (int) pos_before, nullptr))
                    std::fprintf(stderr, "dflash2: ingest_taps failed\n");
            } else {
                st.pos = pos_before + acc + 1;
                chunk_verify_shadow_restore(st, pos_before, acc + 1);   // the rings hold the CONFIRMED rows only
            }
            for (int k2 = 1; k2 <= acc; ++k2) gen_tokens.push_back(block[(size_t) k2]);
            gen_tokens.push_back(tok);
            draft_proposed += nd;
            draft_accepted += acc;
            ++draft_loops;
            if (draft_loops == 1)
                std::fprintf(stderr, "  [dflash] first round: %d drafts, accepted %d, lattice margin %.4f\n",
                             nd, acc, dft.last_margin);
            per.push_back(std::chrono::duration<double, std::milli>(clock::now() - t1).count());
            if (auto_solo) {
                const double toks = (double) acc + 1;
                const double ms = per.back() + draft_ms;
                solo_guard.end_round(toks / ms);
            }
            di += acc + 1;   // a round commits acc drafts + the bonus token - counting rounds here
                             // let st.pos run past max_ctx and walk off the KV page tables
            continue;
        }
        if (dft.attached() && solo_guard.solo_round()) {
            // the auto-solo cooldown: eager solo rounds with the tap hooks attached + a sync after
            // each, so the drafter's ring stays lock-stepped with the target's positions
            const auto t1 = clock::now();
            if (!forward_token(model, st, tok, logits.data(), nullptr, err, dflash_hooks)) { std::fprintf(stderr, "solo cooldown %d: %s\n", di, err.c_str()); return 2; }
            if (!dft.sync(err)) { std::fprintf(stderr, "dflash2 solo sync: %s\n", err.c_str()); return 2; }
            tok = argmax();
            gen_tokens.push_back(tok);
            per.push_back(std::chrono::duration<double, std::milli>(clock::now() - t1).count());
            solo_guard.end_round(1.0 / per.back());
            ++di;
            continue;
        }
        if (dw.loaded() && draft_k > 0) {
            const auto t1 = clock::now();
            int64_t prev_host = tok;
            std::vector<int32_t> drafts((size_t) draft_k);
            std::vector<float> cols((size_t) vocab);
            for (int k2 = 0; k2 < draft_k; ++k2) {
                hipMemcpy(dprev, &prev_host, 8, hipMemcpyHostToDevice);
                if (!dspark_markov_step_gpu(dw1, dw2, dbase_zero, dcols, dprev, dw1prev, dcbv, dcbi,
                                            (int64_t) dw.find("markov_w1.weight")->dims[0],
                                            (int64_t) dw.find("markov_w1.weight")->dims[1],
                                            1, draft_k + 1, k2 + 1, nullptr, err)) break;
                hipMemcpy(cols.data(), dcols, (size_t) vocab * 4, hipMemcpyDeviceToHost);
                int best = 0;
                for (int v2 = 1; v2 < vocab; ++v2) if (cols[(size_t) v2] > cols[best]) best = v2;
                drafts[(size_t) k2] = best;
                prev_host = best;
            }
            std::vector<int> block((size_t) draft_k + 1);
            block[0] = tok;
            for (int k2 = 0; k2 < draft_k; ++k2) block[(size_t) k2 + 1] = drafts[(size_t) k2];
            const int64_t pos_before = st.pos;
            std::vector<float> lall((size_t)(draft_k + 1) * vocab);
            if (!forward_tokens(model, st, block.data(), draft_k + 1, logits.data(), nullptr, err, lall.data())) {
                std::fprintf(stderr, "draft verify: %s\n", err.c_str()); return 2;
            }
            {   // the drift probe: the logits_all[0]'s argmax and the top-2 gap
                int best = 0, second = 0;
                const float* row = lall.data();
                for (int v2 = 1; v2 < vocab; ++v2)
                    if (row[v2] > row[best]) { second = best; best = v2; }
                    else if (row[v2] > row[second]) second = v2;
                std::fprintf(stderr, "  [verify] v%lld pos0: argmax %d (%.4f), second %d (%.4f), gap %.4f\n",
                             (long long) st.pos, best, row[best], second, row[second], row[best] - row[second]);
            }
            int acc = 0;
            for (int k2 = 0; k2 < draft_k; ++k2) {
                int best = 0;
                const float* row = lall.data() + (size_t) k2 * vocab;
                for (int v2 = 1; v2 < vocab; ++v2) if (row[v2] > row[best]) best = v2;
                if (best == block[(size_t) k2 + 1]) { ++acc; tok = block[(size_t) k2 + 1]; }
                else { tok = best; break; }
            }
            // all accepted: the next token comes from the verify's LAST row (the position draft_k's
            // distribution - computed by the verify); the stale single-token logits buffer is wrong
            if (acc == draft_k) {
                int best = 0;
                const float* row = lall.data() + (size_t) draft_k * vocab;
                for (int v2 = 1; v2 < vocab; ++v2) if (row[v2] > row[best]) best = v2;
                tok = best;
            }
            // the KV/state rollback: the verify advanced the state over ALL draft positions, but
            // only block[0]..block[acc] are confirmed - rewind to the confirmed prefix.  The next
            // verify re-writes the rejected slots (self-healing), and the rejected keys sit ahead
            // of the rewound position where the causal mask already drops them.  Without this the
            // rejected drafts stay in the context and every later token conditions on them.
            st.pos = pos_before + acc + 1;
            // the generated tokens: the accepted drafts + the final pick (the anchor was already
            // counted by the previous loop)
            for (int k2 = 1; k2 <= acc; ++k2) gen_tokens.push_back(block[(size_t) k2]);
            gen_tokens.push_back(tok);
            draft_proposed += draft_k;
            draft_accepted += acc;
            ++draft_loops;
            per.push_back(std::chrono::duration<double, std::milli>(clock::now() - t1).count());
            di += acc + 1;   // the same round-vs-token accounting as the dflash branch above
            continue;
        }
        const auto t1 = clock::now();
        if (!forward_token(model, st, tok, logits.data(), nullptr, err)) { std::fprintf(stderr, "decode %d: %s\n", di, err.c_str()); return 2; }
        per.push_back(std::chrono::duration<double, std::milli>(clock::now() - t1).count());
        tok = argmax();
        gen_tokens.push_back(tok);
        ++di;
    }
    // the first token at a new split count captures its graph: the median token is the number, the first is noted
    std::vector<double> sorted(per); std::sort(sorted.begin(), sorted.end());
    const double dec_ms = sorted[sorted.size() / 2] * n;
    size_t free_b = 0, total_b = 0; cudaMemGetInfo(&free_b, &total_b);
    if (synth) std::printf("DECODE-BENCH %s: SYNTHETIC CONTEXT (speed only: position set, pages empty)\n", pack.dir().c_str());
    if (use_dflash) dft.profile_report();
    if (dft.attached()) {
        std::printf("DFLASH-BENCH: proposed %d, accepted %d (%.1f%%), loops %d | per-loop median %.2f ms | mean accepted %.2f | lattice margin %.4f\n",
                    draft_proposed, draft_accepted,
                    draft_proposed ? 100.0 * draft_accepted / draft_proposed : 0.0, draft_loops,
                    per.empty() ? 0.0 : per[per.size() / 2],
                    draft_loops ? (double) (draft_accepted + draft_loops) / draft_loops : 0.0,
                    dft.last_margin);
        std::printf("DFLASH-DIAG: per-slot acceptance:");
        for (int k2 = 0; k2 < 7; ++k2)
            if (slot_seen[k2]) std::printf(" p%d %.1f%%", k2, 100.0 * slot_hits[k2] / slot_seen[k2]);
        std::printf("\n");
        std::printf("DFLASH-BENCH: the first 8 tokens:");
        for (size_t q = 0; q < gen_tokens.size() && q < 8; ++q) std::printf(" %d", gen_tokens[q]);
        std::printf("\n");
        std::printf("DFLASH-BENCH: the first 16 tokens:");
        for (size_t q = 0; q < gen_tokens.size() && q < 16; ++q) std::printf(" %d", gen_tokens[q]);
        std::printf("\n");
        std::printf("DFLASH-BENCH: all tokens:");
        for (size_t q = 0; q < gen_tokens.size(); ++q) std::printf(" %d", gen_tokens[q]);
        std::printf("\n");
    } else if (dw.loaded() && draft_k > 0) {
        std::printf("DRAFT-BENCH: proposed %d, accepted %d (%.1f%%), loops %d | per-loop median %.2f ms\n",
                    draft_proposed, draft_accepted,
                    draft_proposed ? 100.0 * draft_accepted / draft_proposed : 0.0, draft_loops,
                    per.empty() ? 0.0 : per[per.size() / 2]);
        std::printf("DRAFT-BENCH: the first 8 tokens:");
        for (size_t q = 0; q < gen_tokens.size() && q < 8; ++q) std::printf(" %d", gen_tokens[q]);
        std::printf("\n");
        std::printf("DRAFT-BENCH: the first 16 tokens:");
        for (size_t q = 0; q < gen_tokens.size() && q < 16; ++q) std::printf(" %d", gen_tokens[q]);
        std::printf("\n");
    } else {
        std::printf("GREEDY-BENCH: the first 16 tokens:");
        for (size_t q = 0; q < gen_tokens.size() && q < 16; ++q) std::printf(" %d", gen_tokens[q]);
        std::printf("\n");
        std::printf("GREEDY-BENCH: all tokens:");
        for (size_t q = 0; q < gen_tokens.size(); ++q) std::printf(" %d", gen_tokens[q]);
        std::printf("\n");
    }
    std::printf("DECODE-BENCH %s: ctx %d + %d greedy tokens | feed (single-token path) %.1f ms/token | decode median %.2f ms/token = %.1f t/s (min %.2f, first %.1f) at context %d..%d | VRAM %.2f GiB | load %.1f s\n",
                pack.dir().c_str(), ctx, n, feed_ms / std::max(ctx, 1), dec_ms / n, 1000.0 * n / dec_ms, sorted[0], per[0], ctx, ctx + n, (total_b - free_b) / 1073741824.0, load_s);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "--ref-info"))
        return ref_info(argc > 2 ? argv[2] : "docs/dev-log/reference-q2kxl-singlestep.json");
    if (argc < 2 || (argc == 2 && !strcmp(argv[1], "--help"))) {
        std::fprintf(stderr, "usage: %s <pack-dir> [--inventory-only|--dense-test|--attn-test|--visit-test|--ctrl-test|--router-test] | --ref-info <json>\n", argv[0]);
        return argc < 2 ? 2 : 0;
    }
    strata::inkling2::Pack pack;
    std::string err;
    if (!pack.load(argv[1], err)) { std::fprintf(stderr, "pack load: %s\n", err.c_str()); return 2; }
    if (argc > 2 && !strcmp(argv[2], "--dense-test")) { const int d = dense_test(pack); std::printf("RESULT: dense %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--attn-test")) { const int d = attn_test(pack); std::printf("RESULT: attn %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--dyn-tap-test")) { const int d = dyn_tap_test(pack); std::printf("RESULT: dyn-tap %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--visit-test")) { const int d = visit_test(pack); std::printf("RESULT: visit %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--ctrl-test")) { const int d = ctrl_test(pack); std::printf("RESULT: ctrl %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--router-test")) { const int d = router_test(pack); std::printf("RESULT: router %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--head-test")) { const int d = head_test(pack); std::printf("RESULT: head %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--plan-test")) { const int d = plan_test(pack); std::printf("RESULT: plan %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--embd-test")) { const int d = embd_test(pack, argc > 3 ? argv[3] : nullptr); std::printf("RESULT: embd %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--chain-gold-prompt")) {
        // the float64 gold chain over the reference's prompt: --chain-gold-prompt <ref.json> [positions]
        return strata::inkling2::chain_gold_prompt_test(pack, argc > 3 ? argv[3] : "docs/dev-log/reference-q2kxl-singlestep.json", argc > 4 ? atoi(argv[4]) : 3);
    }
    if (argc > 2 && !strcmp(argv[2], "--chain-gold-test")) {
        // the host double gold chain against the GPU rows of STRATA_INKLING_DUMP (first token): --chain-gold-test <dump> <token>
        const int d = strata::inkling2::chain_gold_test(pack, argc > 3 ? argv[3] : "/tmp/chain-dump.bin", argc > 4 ? atoi(argv[4]) : 0);
        return d;
    }
    if (argc > 2 && !strcmp(argv[2], "--q8-test")) { int d = 0; for (int tok : {0, 42}) d |= q8_test(pack, tok); std::printf("RESULT: q8 %s\n", d ? "FAIL" : "OK"); return d; }
    if (argc > 2 && !strcmp(argv[2], "--mix-test")) { const int d = mix_test(pack); std::printf("RESULT: mix %s\n", d ? "FAIL" : "OK"); return d; }
    // every gate/up x down pair of the UD quants: IQ1_S/Q8_0 (0), IQ2_XXS/NVFP4 (5), IQ2_XXS/Q8_0 (12), IQ2_XS/NVFP4 (8),
    // IQ2_S/NVFP4 (9, 17), IQ2_S/Q8_0 (21), IQ2_S/MXFP4 (20)
    if (argc > 2 && !strcmp(argv[2], "--moe2-test")) {
        int d = 0;
        std::vector<int> layers = {0, 5, 12, 8, 9, 17, 21, 20};   // Q2_K_XL's type pairs
        if (const char* ls = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE2_LAYERS", "STRATA_INKLING_MOE2_LAYERS")) {   // another quant's: comma-separated
            layers.clear();
            for (const char* p = ls; *p;) { char* e; layers.push_back((int)strtol(p, &e, 10)); p = *e == ',' ? e + 1 : e; }
        }
        for (int l : layers) d |= moe2_test(pack, l, l, 8);
        std::printf("RESULT: moe2 %s\n", d ? "FAIL" : "OK"); return d;
    }
    if (argc > 2 && !strcmp(argv[2], "--decode-bench")) {
        return decode_bench(pack, argc > 3 ? argv[3] : "docs/dev-log/reference-q2kxl-singlestep.json", argc > 4 ? atoi(argv[4]) : 16384, argc > 5 ? atoi(argv[5]) : 128);
    }
    if (argc > 2 && !strcmp(argv[2], "--verify-small-test")) {
        return verify_small_test(pack, argc > 3 ? argv[3] : "docs/dev-log/reference-q2kxl-singlestep.json", argc > 4 ? atoi(argv[4]) : 0);
    }
    if (argc > 2 && !strcmp(argv[2], "--chain-test")) { const int d = chain_test(pack, argc > 3 ? argv[3] : "docs/dev-log/reference-q2kxl-singlestep.json", argc > 4 ? atoi(argv[4]) : 0); return d; }
    if (argc > 2 && !strcmp(argv[2], "--prefill-bench")) {
        // <pack> --prefill-bench <T>: T synthetic ids through the prompt path (the chunked path
        // under STRATA_INKLING_PREFILL + STRATA_INKLING_CHUNK_SIZE, the per-token path otherwise);
        // the final logits row's argmax + checksum - identical across chunk sizes if the carry holds
        const int T = argc > 3 ? atoi(argv[3]) : 2048;
        strata::inkling2::Inkling2Model model;
        if (!model.load(pack.dir(), nullptr, err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 2; }
        strata::inkling2::ForwardState st;
        strata::inkling2::SessionConfig cfg; cfg.max_ctx = T + 8;
        if (!st.init(cfg, pack.geo(), err)) { std::fprintf(stderr, "state: %s\n", err.c_str()); return 2; }
        std::vector<int> ids((size_t)T);
        { uint64_t s = 0x9e3779b97f4a7c15ull;   // a deterministic LCG, ids across the vocab's body
          for (size_t i = 0; i < ids.size(); ++i) { s = s * 6364136223846793005ull + 1442695040888963407ull; ids[i] = 1000 + (int)((s >> 33) % 199000u); } }
        std::vector<float> logits((size_t)pack.geo().n_vocab);
        const bool chunked = std::getenv("STRATA_INKLING_PREFILL") != nullptr;
        const int CS = chunked && INKLING2MINI_GETENV("STRATA_INKLING2MINI_CHUNK_SIZE", "STRATA_INKLING_CHUNK_SIZE") ? std::atoi(INKLING2MINI_GETENV("STRATA_INKLING2MINI_CHUNK_SIZE", "STRATA_INKLING_CHUNK_SIZE")) : 2048;
        const auto t0 = std::chrono::steady_clock::now();
        if (chunked) {
            for (int i = 0; i < T; i += CS) {
                const int n = std::min(CS, T - i);
                const auto c0 = std::chrono::steady_clock::now();
                if (!forward_tokens(model, st, ids.data() + i, n, logits.data(), nullptr, err)) { std::fprintf(stderr, "forward_tokens: %s\n", err.c_str()); return 2; }
                const double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
                if (T <= 4096) std::printf("  chunk [%d..%d): %.1f ms (%.1f t/s)\n", i, i + n, cms, n * 1000.0 / cms);
            }
        } else {
            for (int i = 0; i < T; ++i)
                if (!forward_token(model, st, ids[i], logits.data(), nullptr, err)) { std::fprintf(stderr, "forward_token: %s\n", err.c_str()); return 2; }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double sum = 0; int am = 0;
        for (int i = 0; i < pack.geo().n_vocab; ++i) { sum += (double)logits[i]; if (logits[i] > logits[am]) am = i; }
        uint64_t bits = 0;
        for (int i = 0; i < pack.geo().n_vocab; ++i) { uint32_t u; std::memcpy(&u, &logits[i], 4); bits = bits * 1099511628211ull + u; }
        std::printf("PREFILL-BENCH: %s CS=%d T=%d: %.1f ms (%.1f t/s) argmax %d checksum %.6f bits %016llx\n",
                    chunked ? "chunked" : "per-token", CS, T, ms, T * 1000.0 / ms, am, sum, (unsigned long long)bits);
        return 0;
    }
    static const char* known[] = {"--inventory-only", "--dense-test", "--attn-test", "--dyn-tap-test", "--visit-test", "--ctrl-test", "--router-test", "--embd-test", "--head-test", "--plan-test", "--q8-test", "--mix-test", "--moe2-test", "--chain-test", "--chain-gold-test", "--chain-gold-prompt", "--decode-bench", "--prefill-bench", "--verify-small-test", nullptr};
    if (argc > 2) {
        bool ok = false;
        for (int i = 0; known[i]; ++i) ok = ok || !strcmp(argv[2], known[i]);
        if (!ok) {
            std::fprintf(stderr, "unknown argument '%s'\nusage: %s <pack-dir> [--inventory-only|--dense-test|--attn-test|--visit-test|--ctrl-test|--router-test] | --ref-info <json>\n", argv[2], argv[0]);
            return 2;
        }
    }
    const int inv = inventory_only(pack);
    if (argc > 2 && !strcmp(argv[2], "--inventory-only")) return inv;
    const int smoke = session_smoke(pack);
    std::printf("RESULT: inventory %s, smoke %s\n", inv ? "FAIL" : "OK", smoke ? "FAIL" : "OK");
    return (inv || smoke) ? 1 : 0;
}
