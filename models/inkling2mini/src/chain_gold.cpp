// src/inkling2mini/chain_gold.cpp - the 48-visit chain of one token in host double arithmetic.
//
// An independent implementation of the walk's orchestration - the reference's mix / control /
// convolve / build_layer / build_output semantics with the Unsloth runtime's pass restart from the
// prelude output - over the pack's weights: every Gemm in double over bf16-rounded weights and
// inputs, the attention quantization (Q8_0 K/V and query, fp16 rel table and gate) mirrored as in
// --attn-test, the experts dequantized on the host (ggml's to_float) with the reference's SiTU.
// The GPU chain's visit rows come from STRATA_INKLING_DUMP; the first visit whose output deviates
// is where the chain's wiring differs from this.
#include "strata/inkling2/model.hpp"
#include "inkling2mini_env.hpp"
#include "strata/inkling2/moe.hpp"

#include "strata/kernels/bf16_bits.hpp"

#include "ggml.h"
#include "gold.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace strata::inkling2 {
namespace {

constexpr int E = 2304, NFF = 1152, HD = 128, NH = 24, NKV = 8;
using Row = std::vector<double>;
using gold::Q81Row;

// STRATA_INKLING_GOLD_EXACT: no Q8_1/bf16/fp16 mirroring anywhere - the chain's semantics in pure float64
bool g_exact = false;
double bf16rd(double v) { return g_exact ? v : (double)strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32((float)v)); }
double f16rd(double v) { return g_exact ? v : [v] { const __half h = __float2half((float)v); return (double)__half2float(h); }(); }
// the dense path's input as native_mmvq sees it (native_quantize_q8_1's arithmetic: d = amax/127 in fp32,
// q = roundf(x/d), the stored scale fp16(d)); --q8-test holds the walk's copy of this exact
Row q81(const Row& x) {
    if (g_exact) return x;
    Row out(x.size());
    for (size_t blk = 0; blk < x.size() / 32; ++blk) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs((float)x[blk * 32 + j]));
        const float d = amax / 127.0f;
        const __half h = __float2half(d);
        const float d16 = __half2float(h);
        for (int j = 0; j < 32; ++j) {
            const float xi = (float)x[blk * 32 + j];
            const float q = amax == 0.f ? 0.f : std::round(xi / d);
            out[blk * 32 + j] = (double)d16 * (double)(int8_t)std::min(127.f, std::max(-127.f, q));
        }
    }
    return out;
}
// a weight tensor's data exactly (ggml's dequant, no bf16 rounding) and whether the chain multiplies it
// through native_mmvq (a quantized type: Q8_1 activations) or in f32 (F32/BF16 sources: raw activations)
Row load_f32(const Pack& p, const std::string& name);
Row load_exact(const Pack& p, const std::string& name, bool* quantized) {
    const TensorRef* t = p.find(name);
    if (!t) { std::fprintf(stderr, "%s\n", name.c_str()); exit(2); }
    *quantized = t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16;
    return load_f32(p, name);
}

// y[r] = sum_i xq[i] * W[r][i] (W exact on load), K = the row length; xq is the chain's form of x:
// the Q8_1 quantization for a quantized weight (forward_lin's native_mmvq path), x itself for an
// f32 one (its fp32 gemv)
void gemv_k(const Row& W, int rows, int K, const Row& xq, Row& y) {
    y.assign(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        const double* w = W.data() + (size_t)r * K;
        for (int i = 0; i < K; ++i) acc += xq[i] * w[i];
        y[r] = acc;
    }
}

Row rms(const Row& x, const Row& w, double eps, int n = E) {
    double ms = 0.0;
    for (int i = 0; i < n; ++i) ms += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ms / n + eps);
    Row y(n);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    return y;
}

// the reference's mix(): normalized states, scores (q . s_norm)/sqrt(E), softmax, weighted sum
Row mix(const std::vector<const Row*>& states, const Row& q, double eps) {
    const int n = (int)states.size();
    std::vector<Row> sn(n);
    std::vector<double> sc(n);
    const Row ones(E, 1.0);
    for (int i = 0; i < n; ++i) sn[i] = rms(*states[i], ones, eps);
    double mx = -INFINITY;
    for (int i = 0; i < n; ++i) {
        double d = 0.0;
        for (int c = 0; c < E; ++c) d += sn[i][c] * q[c];
        sc[i] = d / std::sqrt((double)E);
        mx = std::max(mx, sc[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
    Row out(E, 0.0);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < E; ++c) out[c] += sc[i] / sum * sn[i][c];
    return out;
}

struct Q8W { int8_t q[32] = {}; double d = 0.0; };
Q8W q8(const double* x) {
    Q8W w;
    double am = 0.0;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[i]));
    w.d = am > 0 ? f16rd(am / 127.0) : 0.0;
    for (int i = 0; i < 32; ++i) w.q[i] = w.d > 0 ? (int8_t)std::nearbyint(std::min(127.0, std::max(-127.0, x[i] / w.d))) : 0;
    return w;
}
struct Kv { Q8W k[NKV][4], v[NKV][4]; };   // one cached position

struct GoldLayer {
    Row wq, wk, wv, wrel, wgate, wsink, norm_q, norm_k, norm_v, taps_k, taps_v, qclip, rclip, reltab, cpk, cpv, resq;
    Row wout, taps_post, ffn_norm, ffn_resq, taps_ffn, ctrl_down[4], ctrl_gf[4], rw, rbias;
    int nq = 0;
    bool full = false, has_ctrl = false;
    bool qq = true, qk = true, qv = true, qrel = true, qgate = true, qsink = false, qcpk = false, qcpv = false, qout = true;   // quantized: Q8_1 activations
};

Row load_f32(const Pack& p, const std::string& name) {
    std::vector<float> f;
    std::string err;
    if (!p.dense_f32(*p.find(name), f, err)) { std::fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str()); exit(2); }
    return Row(f.begin(), f.end());
}

GoldLayer load_layer(const Pack& p, int l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    GoldLayer g;
    g.full = (l % 6 == 5);
    g.has_ctrl = p.geo().looped(l);
    g.wq = load_exact(p, b + "attn_q.weight", &g.qq);  g.wk = load_exact(p, b + "attn_k.weight", &g.qk);
    g.wv = load_exact(p, b + "attn_v.weight", &g.qv);  g.wrel = load_exact(p, b + "attn_rel.weight", &g.qrel);
    g.wgate = load_exact(p, b + "attn_gate.weight", &g.qgate);  g.wsink = load_exact(p, b + "attn_sink_proj.weight", &g.qsink);
    g.norm_q = load_f32(p, b + (g.full ? "attn_q_inp_norm.weight" : "attn_norm.weight"));
    g.norm_k = load_f32(p, b + (g.full ? "attn_k_inp_norm.weight" : "attn_norm.weight"));
    g.norm_v = load_f32(p, b + (g.full ? "attn_v_inp_norm.weight" : "attn_norm.weight"));
    g.taps_k = load_f32(p, b + "attn_k_conv.weight");  g.taps_v = load_f32(p, b + "attn_v_conv.weight");
    g.qclip = load_f32(p, b + "attn_q_clip.weight");  g.rclip = load_f32(p, b + "attn_rel_clip.weight");
    {   // the rel table in the kernels' [row][dist] layout, fp16-rounded (the pack's is distance-major)
        const Row raw = load_f32(p, b + "attn_rel_bias.weight");
        g.reltab.resize(16 * 1024);
        for (int d = 0; d < 1024; ++d) for (int i = 0; i < 16; ++i) g.reltab[(size_t)i * 1024 + d] = f16rd(raw[(size_t)d * 16 + i]);
    }
    if (g.full) { g.cpk = load_exact(p, b + "attn_k_conv_proj.weight", &g.qcpk); g.cpv = load_exact(p, b + "attn_v_conv_proj.weight", &g.qcpv); }
    if (p.find(b + "attn_res_query.weight")) { g.resq = load_f32(p, b + "attn_res_query.weight"); g.nq = (int)g.resq.size() / E; }
    g.wout = load_exact(p, b + "attn_output.weight", &g.qout);
    g.taps_post = load_f32(p, b + "attn_post_conv.weight");
    g.ffn_norm = load_f32(p, b + "ffn_norm.weight");
    g.ffn_resq = load_f32(p, b + "ffn_res_query.weight");
    g.taps_ffn = load_f32(p, b + "ffn_post_conv.weight");
    if (g.has_ctrl) {
        static const char* streams[] = {"attn", "k", "v", "mlp"};
        for (int st = 0; st < 4; ++st) {
            const std::string cb = b + "loop_" + streams[st] + "_";
            g.ctrl_down[st] = load_f32(p, cb + "down.weight");   // F32 in the pack: the chain's fp32 products
            const Row gain = load_f32(p, cb + "gain.weight"), forg = load_f32(p, cb + "forget.weight");
            g.ctrl_gf[st].resize(2 * E * 64);
            std::copy(gain.begin(), gain.end(), g.ctrl_gf[st].begin());
            std::copy(forg.begin(), forg.end(), g.ctrl_gf[st].begin() + (size_t)E * 64);
        }
    }
    g.rw = load_f32(p, b + "ffn_gate_inp.weight");   // the router in fp32, as the chain and the reference do
    g.rbias = load_f32(p, b + "exp_probs_b.bias");
    return g;
}

static double gg0(const GoldLayer& g, int stream, const Row& rank, int i) { double v = 0; for (int r = 0; r < 64; ++r) v += rank[r] * g.ctrl_gf[stream][(size_t)i * 64 + r]; return v; }
static double ff0(const GoldLayer& g, int stream, const Row& rank, int i) { double v = 0; for (int r = 0; r < 64; ++r) v += rank[r] * g.ctrl_gf[stream][((size_t)E + i) * 64 + r]; return v; }
// the reference's control() then the layer's norm
Row control(const GoldLayer& g, int stream, const Row& dest, const Row& msg, const Row& norm, double eps) {
    const Row ones(E, 1.0);
    const Row nd = rms(dest, ones, eps), nm = rms(msg, ones, eps);
    Row rank(64, 0.0);
    for (int r = 0; r < 64; ++r) {
        double acc = 0.0;
        const double* w = g.ctrl_down[stream].data() + (size_t)r * 2 * E;
        for (int i = 0; i < E; ++i) acc += (double)(float)nd[i] * w[i] + (double)(float)nm[i] * w[E + i];
        rank[r] = (double)(float)acc;
    }
    Row y(E);
    for (int i = 0; i < E; ++i) {
        double gg = 0.0, ff = 0.0;
        const double* wg = g.ctrl_gf[stream].data() + (size_t)i * 64;
        const double* wf = g.ctrl_gf[stream].data() + ((size_t)E + i) * 64;
        for (int r = 0; r < 64; ++r) { gg += rank[r] * wg[r]; ff += rank[r] * wf[r]; }
        y[i] = (1.0 - std::tanh(ff)) * dest[i] + std::tanh(gg) * msg[i];
    }
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_CTRL", "STRATA_INKLING_CTRL")) {
        Row out = rms(y, norm, eps);
        double ms = 0; for (int i = 0; i < E; ++i) ms += y[i] * y[i];
        const double red = 1.0 / std::sqrt(ms / E + eps);
        std::printf("    ctrl stream %d: rank %.4g %.4g %.4g | g %.4g %.4g | f %.4g %.4g | dest %.4g msg %.4g norm %.4g | y0 %.4g out %.4g %.4g %.4g -> red %.4g (rms(y) %.4g)\n", stream, rank[0], rank[1], rank[2],
                    std::tanh(gg0(g, stream, rank, 0)), std::tanh(gg0(g, stream, rank, 1)), std::tanh(ff0(g, stream, rank, 0)), std::tanh(ff0(g, stream, rank, 1)),
                    dest[0], msg[0], norm[0], y[0], out[0], out[1], out[2], red, std::sqrt(ms / E));
    }
    return rms(y, norm, eps);
}

Q81Row q81s(const Row& x) { return gold::q81s(x, g_exact); }
void expert_gold(const Pack& p, int layer, int id, const Q81Row& xq, Row& out) { gold::expert_gold(p, layer, id, xq, out, g_exact); }

struct GoldChain {
    const Pack& pack;
    const Geometry& geo;
    const double eps;
    std::map<int, GoldLayer> layers;
    Row msg_rows[12][4];
    Row out_resq, out_norm;
    Row buf[8];
    std::vector<Row> rings_k, rings_v, rings_a, rings_m;   // [48] rows of 3*1024 / 3*E
    std::vector<std::vector<Kv>> cache;                    // [48][cpos]
    int pos = 0;
    const GoldLayer& L(int l) {
        auto it = layers.find(l);
        if (it == layers.end()) it = layers.emplace(l, load_layer(pack, l)).first;
        return it->second;
    }
    GoldChain(const Pack& p) : pack(p), geo(p.geo()), eps(p.geo().rms_eps) {
        // the message queries: loop_res_query (q2) and loop_kv_res_query (kv) [core][2][E] -> rows
        // (q, k, v, mlp) = [q2[2i], kv[2i], kv[2i+1], q2[2i+1]] (Inkling2Model::msg_query's formula)
        const Row q2 = load_f32(p, "loop_res_query.weight"), kv = load_f32(p, "loop_kv_res_query.weight");
        for (int i = 0; i < 12; ++i)
            for (int st = 0; st < 4; ++st) {
                const int src = st == 0 ? 2 * i : st == 1 ? 2 * i : st == 2 ? 2 * i + 1 : 2 * i + 1;
                const Row& tab = (st == 0 || st == 3) ? q2 : kv;
                msg_rows[i][st].assign(E, 0.0);
                for (int e = 0; e < E; ++e) msg_rows[i][st][e] = tab[(size_t)src * E + e];
            }
        out_resq = load_f32(p, "output_res_query.weight");
        out_norm = load_f32(p, "output_norm.weight");
        rings_k.assign(48, Row(3 * 1024, 0.0)); rings_v.assign(48, Row(3 * 1024, 0.0));
        rings_a.assign(48, Row(3 * E, 0.0)); rings_m.assign(48, Row(3 * E, 0.0));
        cache.assign(48, {});
        for (int i = 0; i < 8; ++i) buf[i].assign(E, 0.0);
    }
    // the attention of visit v: yq/yk/yv/yrel/ysink/ygate rows (f32 projections), dyn taps on full layers
    Row attention(int v, const GoldLayer& g, const Row& yq, const Row& yk, const Row& yv, const Row& yrel,
                  const Row& ysink, const Row& ygate, const Row& dynk, const Row& dynv) {
        const double qk_clip = geo.qk_clip, rel_clip = geo.rel_clip;
        const double tau = g.full ? 1.0 + geo.log_alpha * std::log(std::max((pos + 1) / (double)geo.log_floor, 1.0)) : 1.0;
        Row& rk = rings_k[(size_t)v]; Row& rv = rings_v[(size_t)v];
        // K/V: the conv over the raw-projection ring, clip / rms norm, Q8
        const double inv_k = g.full ? 1.0 / 3.0 : std::sqrt(1.0 / 5.0);
        Kv kv_now;
        for (int g4 = 0; g4 < NKV; ++g4) {
            double kval[HD], vval[HD], ssk = 0.0, ssv = 0.0;
            for (int d = 0; d < HD; ++d) {
                const int c = g4 * HD + d;
                double acc_k = 0.0, acc_v = 0.0;
                for (int j = 0; j < 4; ++j) {
                    const int pp = pos - j;
                    const double xk = pp == pos ? yk[c] : (pp < 0 ? 0.0 : rk[(size_t)(pp % 3) * 1024 + c]);
                    const double xv = pp == pos ? yv[c] : (pp < 0 ? 0.0 : rv[(size_t)(pp % 3) * 1024 + c]);
                    double tk = g.taps_k[(size_t)c * 4 + (3 - j)], tv = g.taps_v[(size_t)c * 4 + (3 - j)];
                    if (g.full) { tk += dynk[(size_t)g4 * 4 + j]; tv += dynv[(size_t)g4 * 4 + j]; }
                    acc_k += tk * xk; acc_v += tv * xv;
                }
                kval[d] = (acc_k + yk[c]) * inv_k; vval[d] = (acc_v + yv[c]) * inv_k;
                ssk += kval[d] * kval[d]; ssv += vval[d] * vval[d];
            }
            const double fk = std::min(qk_clip / (std::sqrt(ssk) + 1e-6), 1.0);
            const double fv = 1.0 / std::sqrt(ssv / HD + 1e-6);
            for (int b = 0; b < 4; ++b) {
                double bk[32], bv[32];
                for (int d = 0; d < 32; ++d) { bk[d] = kval[b * 32 + d] * fk; bv[d] = vval[b * 32 + d] * fv; }
                kv_now.k[g4][b] = q8(bk); kv_now.v[g4][b] = q8(bv);
            }
        }
        for (int c = 0; c < 1024; ++c) { rk[(size_t)(pos % 3) * 1024 + c] = yk[c]; rv[(size_t)(pos % 3) * 1024 + c] = yv[c]; }
        cache[(size_t)v].push_back(kv_now);
        // the query: y_q * q_clip, fq, Q8 per block (STRATA_INKLING_QFLOAT: kept in float, as llama.cpp does)
        const bool qfloat = INKLING2MINI_GETENV("STRATA_INKLING2MINI_QFLOAT", "STRATA_INKLING_QFLOAT") != nullptr;
        Q8W qw[NH][4];
        Row qf;
        if (qfloat) qf.assign(NH * HD, 0.0);
        for (int h = 0; h < NH; ++h) {
            double ss = 0.0, q[HD];
            for (int d = 0; d < HD; ++d) { q[d] = yq[(size_t)h * HD + d] * g.qclip[(size_t)h * HD + d]; ss += q[d] * q[d]; }
            const double fq = std::min(qk_clip / (std::sqrt(ss) + 1e-6), 1.0) * tau / std::sqrt((double)HD);   // + the 1/sqrt(128) score scale
            for (int b = 0; b < 4; ++b) {
                double blk[32];
                for (int d = 0; d < 32; ++d) blk[d] = q[b * 32 + d] * fq;
                qw[h][b] = q8(blk);
                if (qfloat) for (int d = 0; d < 32; ++d) qf[(size_t)h * HD + b * 32 + d] = blk[d];
            }
        }
        Row sr(NH * 16);
        for (int h = 0; h < NH; ++h) {
            double rs = 0.0;
            for (int i = 0; i < 16; ++i) { sr[h * 16 + i] = yrel[h * 16 + i] * g.rclip[h * 16 + i]; rs += sr[h * 16 + i] * sr[h * 16 + i]; }
            const double fr = std::min(rel_clip / (std::sqrt(rs) + 1e-6), 1.0) * tau;
            for (int i = 0; i < 16; ++i) sr[h * 16 + i] *= fr;
        }
        Row out(NH * HD, 0.0);
        const auto& cach = cache[(size_t)v];
        for (int h = 0; h < NH; ++h) {
            const int g4 = h / 3;
            double m = -INFINITY, l = 0.0;
            Row acc(HD, 0.0);
            for (int cp = 0; cp <= pos; ++cp) {
                double score = 0.0;
                for (int b = 0; b < 4; ++b) {
                    double s = 0.0;
                    if (qfloat) { for (int d = 0; d < 32; ++d) s += qf[(size_t)h * HD + b * 32 + d] * (double)cach[cp].k[g4][b].q[d]; score += s * cach[cp].k[g4][b].d; }
                    else { for (int d = 0; d < 32; ++d) s += (double)qw[h][b].q[d] * cach[cp].k[g4][b].q[d]; score += s * qw[h][b].d * cach[cp].k[g4][b].d; }
                }
                double rb = 0.0;
                for (int i = 0; i < 16; ++i) rb += sr[h * 16 + i] * g.reltab[(size_t)i * 1024 + (pos - cp)];
                score += rb;
                const double mn = std::max(m, score), al = std::exp(m - mn), pr = std::exp(score - mn);
                m = mn; l = l * al + pr;
                for (int d = 0; d < HD; ++d) acc[d] = acc[d] * al + pr * cach[cp].v[g4][d / 32].d * (double)cach[cp].v[g4][d / 32].q[d % 32];
            }
            const double lse = m + std::log(l);
            const double sink_scale = 1.0 / (1.0 + std::exp(ysink[h] - lse));
            const double inv = sink_scale / l;
            for (int d = 0; d < HD; ++d) {
                const double gate = 1.0 / (1.0 + std::exp(-f16rd(ygate[(size_t)h * HD + d])));
                out[(size_t)h * HD + d] = f16rd(acc[d] * inv * gate);
            }
        }
        return out;
    }
    // one visit; returns the output row; `blocks` per the plan step. `in_gpu`: the chain's own normed
    // input rows (STRATA_INKLING_DUMP), taken as they are - the visit's input stage is then the
    // chain's, and the gold checks attention, post-attention, mixes, experts and convolutions only
    Row visit(const VisitStep& s, const Row& hid, const Row* const* in_gpu = nullptr) {
        const int v = s.visit, l = s.layer;
        const GoldLayer& g = L(l);
        const Row* norms[3] = {&g.norm_q, &g.norm_k, &g.norm_v};
        Row in[3];
        if (in_gpu) {
            for (int j = 0; j < 3; ++j) in[j] = *in_gpu[j];
        } else if (g.nq == 0) { in[0] = rms(hid, g.norm_q, eps); in[1] = in[0]; in[2] = in[0]; }
        else {
            std::vector<const Row*> st;
            for (int i = 0; i < s.n_blocks; ++i) st.push_back(&buf[s.blocks[i]]);
            st.push_back(&hid);
            Row mixed[3];
            for (int j = 0; j < g.nq; ++j) { Row q(g.resq.begin() + (size_t)j * E, g.resq.begin() + (size_t)(j + 1) * E); mixed[j] = mix(st, q, eps); }
            if (!s.msgs) {
                if (g.full) for (int j = 0; j < 3; ++j) in[j] = rms(mixed[j], *norms[j], eps);
                else { in[0] = rms(mixed[0], g.norm_q, eps); in[1] = in[0]; in[2] = in[0]; }
            } else {
                Row msgs[4];
                for (int c = 0; c < 4; ++c) msgs[c] = mix({&buf[s.bank[0]], &buf[s.bank[1]]}, msg_rows[l - geo.loop_start][c], eps);
                for (int j = 0; j < 3; ++j) in[j] = control(g, j, mixed[g.full ? j : 0], msgs[j], *norms[j], eps);
                if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_VISIT", "STRATA_INKLING_VISIT") && atoi(INKLING2MINI_GETENV("STRATA_INKLING2MINI_VISIT", "STRATA_INKLING_VISIT")) == v) {
                    auto pr = [&](const Row& r, const char* what) { double s2 = 0; for (int i = 0; i < E; ++i) s2 += r[i] * r[i]; std::printf("    v%d %s: rms %.4f first3 %.5f %.5f %.5f\n", v, what, std::sqrt(s2 / E), r[0], r[1], r[2]); };
                    pr(hid, "hid"); pr(mixed[0], "mix_out");
                    for (int c = 0; c < 4; ++c) { char w[16]; snprintf(w, 16, "msgs%d", c); pr(msgs[c], w); }
                    pr(in[0], "in0"); pr(in[1], "in1"); pr(in[2], "in2");
                    double s2 = 0; for (int i = 0; i < E; ++i) s2 += buf[s.bank[0]][i] * buf[s.bank[0]][i]; std::printf("    v%d bank0: rms %.4f\n", v, std::sqrt(s2 / E));
                    s2 = 0; for (int i = 0; i < E; ++i) s2 += buf[s.bank[1]][i] * buf[s.bank[1]][i]; std::printf("    v%d bank1: rms %.4f\n", v, std::sqrt(s2 / E));
                    for (int c = 0; c < 4; ++c) { s2 = 0; for (int i = 0; i < E; ++i) s2 += msg_rows[l - geo.loop_start][c][i] * msg_rows[l - geo.loop_start][c][i]; std::printf("    v%d msgq%d: rms %.4f\n", v, c, std::sqrt(s2 / E)); }
                }
            }
        }
        Row yq, yk, yv, yrel, ygate, ysink, dynk, dynv;
        const Row inq[3] = {q81(in[0]), q81(in[1]), q81(in[2])};   // the chain's Q8_1 form of the normed inputs
        gemv_k(g.wq, 3072, E, g.qq ? inq[0] : in[0], yq); gemv_k(g.wk, 1024, E, g.qk ? inq[1] : in[1], yk);
        gemv_k(g.wv, 1024, E, g.qv ? inq[2] : in[2], yv);
        gemv_k(g.wrel, 384, E, g.qrel ? inq[0] : in[0], yrel); gemv_k(g.wgate, 3072, E, g.qgate ? inq[0] : in[0], ygate);
        gemv_k(g.wsink, 24, E, g.qsink ? inq[0] : in[0], ysink);
        if (g.full) { const Row iq1 = q81(in[1]), iq2 = q81(in[2]); gemv_k(g.cpk, 32, E, g.qcpk ? iq1 : in[1], dynk); gemv_k(g.cpv, 32, E, g.qcpv ? iq2 : in[2], dynv); }
        else { dynk.assign(32, 0.0); dynv.assign(32, 0.0); }
        Row attn = attention(v, g, yq, yk, yv, yrel, ysink, ygate, dynk, dynv);
        // post-attention: wo over the fp16 attention rows (bf16-rounded as the Gemm sees them), the
        // residual conv over the a ring, the boundary residual
        const Row attn_q = q81(attn);   // the fp16 attention row widened and quantized as the chain does
        Row o;   // [E] = attn_q . wout^T with K = 3072 (exact weights)
        o.assign(E, 0.0);
        for (int n = 0; n < E; ++n) { double acc = 0.0; const double* w = g.wout.data() + (size_t)n * 3072; for (int i = 0; i < 3072; ++i) acc += attn_q[i] * w[i]; o[n] = acc; }
        Row& ra = rings_a[(size_t)v];
        Row resid(E);
        const bool boundary = (l % 6 == 0);
        for (int c = 0; c < E; ++c) {
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) {
                const int p = pos - k;
                const double x = p == pos ? o[c] : (p >= 0 ? ra[(size_t)(p % 3) * E + c] : 0.0);
                acc += g.taps_post[(size_t)c * 4 + (3 - k)] * x;
            }
            const double conv = (acc + o[c]) * std::sqrt(1.0 / 5.0);
            resid[c] = boundary ? conv : conv + hid[c];
            ra[(size_t)(pos % 3) * E + c] = o[c];
        }
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_ROUTER", "STRATA_INKLING_ROUTER")) { double rs = 0, ra = 0; for (int i = 0; i < E; ++i) { rs += resid[i]; ra += std::fabs(resid[i]); }
            std::printf("    gold v%d L%d resid: sum %.6f abs %.6f first %.6f %.6f\n", v, l, rs, ra, resid[0], resid[1]); }
        // MLP input: ffn_res_query mix over [blocks (with the boundary input)..., resid], controller or norm
        std::vector<const Row*> st;
        for (int i = 0; i < s.n_blocks; ++i) st.push_back(&buf[s.blocks[i]]);
        if (boundary) st.push_back(&hid);
        st.push_back(&resid);
        Row mlp = mix(st, g.ffn_resq, eps);
        if (s.msgs) mlp = control(g, 3, mlp, mix({&buf[s.bank[0]], &buf[s.bank[1]]}, msg_rows[l - geo.loop_start][3], eps), g.ffn_norm, eps);
        else mlp = rms(mlp, g.ffn_norm, eps);
        const Q81Row xq = q81s(mlp);   // the chain: native_quantize_q8_1 of the MLP input
        // router: sigmoid logits (fp32: the f32 weights against the f32 MLP input), top-8 by sigmoid + bias
        Row logits(128, 0.0);
        for (int e = 0; e < 128; ++e) { double acc = 0.0; const double* w = g.rw.data() + (size_t)e * E; for (int i = 0; i < E; ++i) acc += mlp[i] * w[i]; logits[e] = acc; }
        std::vector<int> order(128);
        for (int e = 0; e < 128; ++e) order[e] = e;
        auto sig = [&](int e) { return 1.0 / (1.0 + std::exp(-logits[e])); };
        std::sort(order.begin(), order.end(), [&](int a, int b) { const double sa = sig(a) + g.rbias[a], sb = sig(b) + g.rbias[b]; return sa > sb || (sa == sb && a < b); });
        double sum = 0.0;
        for (int r = 0; r < 8; ++r) sum += sig(order[r]);
        Row moe(E, 0.0), eo;
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_ROUTER", "STRATA_INKLING_ROUTER")) {
            { double ms = 0, ma = 0; for (int i = 0; i < E; ++i) { ms += mlp[i]; ma += std::fabs(mlp[i]); }
              std::printf("    gold v%d L%d mlp_in: sum %.6f abs %.6f first %.6f %.6f\n", v, l, ms, ma, mlp[0], mlp[1]); }
            std::printf("    router L%d: ids", l);
            for (int r = 0; r < 8; ++r) std::printf(" %d", order[r]);
            std::printf(" | w"); for (int r = 0; r < 8; ++r) std::printf(" %.3f", sig(order[r]) / (sum + 1e-20) * 8.0);
            std::printf(" | gap 8th-9th %.2e\n", (sig(order[7]) + g.rbias[order[7]]) - (sig(order[8]) + g.rbias[order[8]]));
        }
        {   // the eight experts in parallel (independent dots); each thread its own output row
            std::vector<Row> eos(8, Row(E, 0.0));
            std::vector<std::thread> th;
            for (int r = 0; r < 8; ++r) th.emplace_back([&, r] { expert_gold(pack, l, order[r], xq, eos[r]); });
            for (auto& t : th) t.join();
            for (int r = 0; r < 8; ++r) { const double w = sig(order[r]) / (sum + 1e-20) * 8.0; for (int i = 0; i < E; ++i) moe[i] += w * eos[r][i]; }
        }
        if (const char* pv = INKLING2MINI_GETENV("STRATA_INKLING2MINI_PERTURB", "STRATA_INKLING_PERTURB")) {   // the instability probe: a deterministic relative noise on the visit's expert output
            const double p = atof(pv);
            unsigned hsh = 2166136261u ^ (unsigned)l;
            for (int i = 0; i < E; ++i) { hsh ^= (unsigned)i; hsh *= 16777619u; moe[i] *= 1.0 + p * (((hsh >> 8) & 0xffff) / 32768.0 - 1.0); }
        }
        // the expert output's residual conv over the m ring, the layer residual
        Row& rm = rings_m[(size_t)v];
        Row out(E);
        for (int c = 0; c < E; ++c) {
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) {
                const int p = pos - k;
                const double x = p == pos ? moe[c] : (p >= 0 ? rm[(size_t)(p % 3) * E + c] : 0.0);
                acc += g.taps_ffn[(size_t)c * 4 + (3 - k)] * x;
            }
            out[c] = resid[c] + (acc + moe[c]) * std::sqrt(1.0 / 5.0);
            rm[(size_t)(pos % 3) * E + c] = moe[c];
        }
        return out;
    }
    Row run(int token, const std::vector<VisitStep>& plan, std::vector<Row>& visit_outs, const std::vector<Row>* gpu_rows = nullptr) {
        std::vector<float> embf(E);
        std::string err;
        if (!pack.embedding_row_f32(token, embf.data(), err)) { std::fprintf(stderr, "embedding row: %s\n", err.c_str()); exit(2); }
        Row emb(embf.begin(), embf.end());
        Row embn = load_f32(pack, "token_embd_norm.weight");
        buf[ForwardState::X0] = rms(emb, embn, eps);
        for (const VisitStep& s : plan) {
            Row hid = buf[s.hid_buf];
            Row out;
            if (gpu_rows) {   // the dump's four rows per visit: in0, in1, in2, out
                const Row* inr[3] = {&(*gpu_rows)[(size_t)s.visit * 4], &(*gpu_rows)[(size_t)s.visit * 4 + 1], &(*gpu_rows)[(size_t)s.visit * 4 + 2]};
                out = visit(s, hid, inr);
            } else out = visit(s, hid);
            buf[s.out_buf] = out;
            visit_outs.push_back(out);
        }
        const VisitStep& last = plan.back();
        std::vector<const Row*> st;
        for (int i = 0; i < last.n_blocks; ++i) st.push_back(&buf[last.blocks[i]]);
        st.push_back(&buf[last.out_buf]);
        return rms(mix(st, out_resq, eps), out_norm, eps);
    }
};

// the head in double: the Q4_K output.weight dequantized on the host (ggml), the final normed state
// through it, the softcap; the top-k ids with their log-probabilities over the unpadded vocabulary
std::vector<std::pair<int, double>> gold_head(const Pack& p, const Row& state, int k) {
    std::vector<float> w;
    std::string err;
    if (!p.dense_f32(*p.find("output.weight"), w, err)) { std::fprintf(stderr, "head: %s\n", err.c_str()); exit(2); }
    const int rows = (int)p.find("output.weight")->ne[1], nv = p.geo().n_vocab;
    std::vector<double> lp(rows);
    const Row sq = q81(state);   // the chain: a Q8_1 final state through native_mmvq over the exact Q4_K codes
    for (int n = 0; n < rows; ++n) {
        double acc = 0.0;
        const float* wr = w.data() + (size_t)n * E;
        for (int i = 0; i < E; ++i) acc += sq[i] * (double)wr[i];
        lp[n] = 30.0 * std::tanh(acc / 30.0);
    }
    double mx = -INFINITY, se = 0.0;
    for (int n = 0; n < nv; ++n) mx = std::max(mx, lp[n]);
    for (int n = 0; n < nv; ++n) { lp[n] -= mx; se += std::exp(lp[n]); }
    for (int n = 0; n < nv; ++n) lp[n] = lp[n] - std::log(se);
    std::vector<int> idx(nv);
    for (int n = 0; n < nv; ++n) idx[n] = n;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lp[a] > lp[b]; });
    std::vector<std::pair<int, double>> out;
    for (int i = 0; i < k; ++i) out.emplace_back(idx[i], lp[idx[i]]);
    return out;
}

}  // namespace

// the float64 chain over the reference's prompt and teacher-forced generated ids: the prompt-end
// top-5 against the reference's first entry, then the per-position top-1 against its - the gold's
// own parity with the runtime that produced the reference (what the GPU chain inherits)
int chain_gold_prompt_test(const Pack& pack, const char* ref_path, int positions) {
    g_exact = INKLING2MINI_GETENV("STRATA_INKLING2MINI_GOLD_EXACT", "STRATA_INKLING_GOLD_EXACT") != nullptr;
    setenv("STRATA_INKLING2MINI_QFLOAT", "1", 1);   // the chain carries the query in float
    std::vector<int> prompt, gen;
    {   // a minimal JSON scan for the two id arrays (prompt_token_ids_templated, content_logprobs[].id)
        FILE* f = fopen(ref_path, "rb");
        if (!f) { std::fprintf(stderr, "reference %s\n", ref_path); return 2; }
        std::string j; fseek(f, 0, SEEK_END); j.resize((size_t)ftell(f)); fseek(f, 0, SEEK_SET);
        if (fread(j.data(), 1, j.size(), f) != j.size()) return 2;
        fclose(f);
        auto ids_after = [&](const char* key, std::vector<int>& out) {
            const size_t k = j.find(std::string("\"") + key + "\""); if (k == std::string::npos) return;
            const size_t a = j.find('[', k); size_t i = a + 1; bool in = false; int v = 0;
            for (; j[i] != ']' && i < j.size(); ++i) { if (isdigit((unsigned char)j[i])) { in = true; v = v * 10 + (j[i] - '0'); } else if (in) { out.push_back(v); in = false; v = 0; } }
        };
        ids_after("prompt_token_ids_templated", prompt);
        // content_logprobs: the "id" of each entry, in order
        const size_t c = j.find("\"content_logprobs\"");
        if (c != std::string::npos) {
            size_t i = j.find('[', c); int depth = 0;
            while (i < j.size()) { if (j[i] == '[') ++depth; else if (j[i] == ']') { if (--depth == 0) break; } ++i; }
            // each entry object's own "id": the first one at depth 1 (the top_logprobs' ids sit deeper)
            int d2 = 0;
            for (size_t k2 = j.find('[', c); k2 < i; ++k2) {
                if (j[k2] == '{') ++d2;
                else if (j[k2] == '}') --d2;
                else if (d2 == 1 && j.compare(k2, 4, "\"id\"") == 0) {
                    size_t q = k2 + 4;
                    while (j[q] != ':' && q < j.size()) ++q;
                    gen.push_back(atoi(j.c_str() + q + 1));
                }
            }
        }
    }
    std::printf("gold prompt run: %zu prompt ids, %zu generated ids\n", prompt.size(), gen.size());
    const Geometry& geo = pack.geo();
    const std::vector<VisitStep> plan = walk_plan(geo);
    GoldChain gold(pack);
    std::vector<Row> outs;
    auto t0 = std::chrono::steady_clock::now();
    int tok = -1;
    for (size_t i = 0; i < prompt.size(); ++i) {
        Row fin = gold.run(prompt[i], plan, outs);
        if (i + 1 < prompt.size()) continue;
        auto top = gold_head(pack, fin, 5);
        std::printf("  prompt end (%.0f s): top-5", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        for (auto& [id, l] : top) std::printf(" %d(%.2f)", id, l);
        std::printf("  | reference first id %d\n", gen.empty() ? -1 : gen[0]);
    }
    const int n_pos = std::min(positions, (int)gen.size() - 1);
    int match = 0;
    for (int i = 0; i < n_pos; ++i) {
        Row fin = gold.run(gen[i], plan, outs);
        auto top = gold_head(pack, fin, 5);
        const bool ok = top[0].first == gen[i + 1];
        match += ok;
        std::printf("  pos %2d: fed %d -> gold top-1 %d (ref %d) %s | top-5:", i, gen[i], top[0].first, gen[i + 1], ok ? "match" : "MISMATCH");
        for (auto& [id, l] : top) std::printf(" %d(%.2f)", id, l);
        std::printf("\n");
    }
    std::printf("RESULT: gold-prompt %d/%d generated top-1 match, %.1f s/token\n", match, n_pos,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (prompt.size() + n_pos));
    (void)tok;
    return match == n_pos ? 0 : 1;
}

int chain_gold_test(const Pack& pack, const char* dump_path, int token) {
    g_exact = INKLING2MINI_GETENV("STRATA_INKLING2MINI_GOLD_EXACT", "STRATA_INKLING_GOLD_EXACT") != nullptr;
    const Geometry& geo = pack.geo();
    const std::vector<VisitStep> plan = walk_plan(geo);
    std::printf("gold chain: %zu visits, token %d, dump %s (the chain's own normed inputs per visit)\n", plan.size(), token, dump_path);
    // the dump holds f32 rows: per visit in0, in1, in2 (the chain's normed inputs) and out; then the final state
    FILE* f = fopen(dump_path, "rb");
    if (!f) { std::fprintf(stderr, "dump %s\n", dump_path); return 2; }
    std::vector<Row> gpu_rows((size_t)plan.size() * 4 + 1, Row(E));
    for (size_t i = 0; i < gpu_rows.size(); ++i) {
        std::vector<float> r(E);
        if (fread(r.data(), 4, E, f) != (size_t)E) { std::fclose(f); std::fprintf(stderr, "dump: short\n"); return 2; }
        for (int c = 0; c < E; ++c) gpu_rows[i][c] = r[c];
    }
    fclose(f);
    const Row gpu_final = gpu_rows.back();
    gpu_rows.resize(plan.size() * 4);
    GoldChain gold(pack);
    std::vector<Row> outs;
    const Row final_row = gold.run(token, plan, outs, &gpu_rows);
    std::vector<Row> gpu(plan.size());
    for (size_t i = 0; i < plan.size(); ++i) gpu[i] = gpu_rows[(size_t)i * 4 + 3];
    int first_bad = -1; int bad = 0;
    for (size_t i = 0; i < plan.size(); ++i) {
        double num = 0, den = 0, gn = 0;
        for (int c = 0; c < E; ++c) { const double d = gpu[i][c] - outs[i][c]; num += d * d; den += outs[i][c] * outs[i][c]; gn += gpu[i][c] * gpu[i][c]; }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        const bool b = rel > 2e-2;
        if (b) { bad++; if (first_bad < 0) first_bad = (int)i; }
        if (i < 6 || b || i % 6 == 0)
            std::printf("  visit %2d L%-2d p%d: |gpu-gold|/|gold| = %.2e (|gold| %.3f, |gpu| %.3f) %s\n", i, plan[i].layer, plan[i].pass_, rel,
                        std::sqrt(den / E), std::sqrt(gn / E), b ? "DIFFERS" : "ok");
    }
    if (const char* op = INKLING2MINI_GETENV("STRATA_INKLING2MINI_GOLD_OUT", "STRATA_INKLING_GOLD_OUT")) { if (FILE* f = fopen(op, "wb")) { std::vector<float> r(E); for (int c = 0; c < E; ++c) r[c] = (float)final_row[c]; fwrite(r.data(), 4, E, f); fclose(f); } }
    { double num = 0, den = 0; for (int c = 0; c < E; ++c) { const double d = gpu_final[c] - final_row[c]; num += d * d; den += final_row[c] * final_row[c]; }
      std::printf("  final normed state: |gpu-gold|/|gold| = %.2e %s\n", std::sqrt(num / den), std::sqrt(num / den) > 2e-2 ? "DIFFERS" : "ok"); }
    std::printf("RESULT: chain-gold %s (%d visits differ, first at %d)\n", bad ? "FAIL" : "OK", bad, first_bad);
    return bad ? 1 : 0;
}

}  // namespace strata::inkling2
