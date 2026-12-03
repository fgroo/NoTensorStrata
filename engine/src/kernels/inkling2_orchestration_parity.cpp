// src/kernels/inkling2_orchestration_parity.cpp - M2c: visit orchestration + NVFP4 GEMV parity.
// Covers: conv4 raw-state save (bitwise), profiles GEMM (R @ rel_table, fp32-acc/fp16-store),
// the 48-visit decode driver end-to-end at the spec's ring-wrap position (q_pos=1050: page 0 of the
// SWA ring holds pos 27..63 and 1024..1050 simultaneously) vs a full host double-gold, the visit
// classification and auto-switch rule, and the bitlab-validated NVFP4 x Q8_0 dp4a GEMV (M=1..4,
// synthetic weights, exact integer dots in the gold).
#include "strata/kernels/inkling2_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
using k::KvPageQ8SoA;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc"); ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset"); return p;
}
uint16_t f16_from_f32(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
float f32_from_f16(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }
void quant_q8_0_block(const float* x, int n, int32_t* codes_out, uint16_t* scale_out) {
    float amax = 0.f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float sc_f = amax > 0.f ? amax / 127.f : 0.f;
    const uint16_t sh = f16_from_f32(sc_f);
    const float sc = f32_from_f16(sh);
    for (int i = 0; i < n; ++i)
        codes_out[i] = sc > 0.f ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(x[i] / sc))) : 0;
    *scale_out = sh;
}
double ue4m3_val(uint8_t b) {   // ggml semantics (NaN code 0x7F maps to 0)
    if (b == 0 || b == 0x7F) return 0.0;
    const int e = (b >> 3) & 0xF, m = b & 7;
    if (e == 0) return std::ldexp(m, -9);
    return std::ldexp(1.0 + m / 8.0, e - 7);
}
const int LUT2[8] = {0, 1, 2, 3, 4, 6, 8, 12};  // kvalues_fp4 = 2*E2M1

void test_conv4_save() {
    std::mt19937 rng(11); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> kcur(8 * 128), vcur(8 * 128), ks(5 * 3 * 8 * 128, -7.f), vs(5 * 3 * 8 * 128, 7.f);
    for (auto& v : kcur) v = nd(rng);
    for (auto& v : vcur) v = nd(rng);
    float* dks = dalloc<float>(ks.size()); float* dvs = dalloc<float>(vs.size());
    float* dk = dalloc<float>(kcur.size()); float* dv = dalloc<float>(vcur.size());
    ck(cudaMemcpy(dks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice), "ks");
    ck(cudaMemcpy(dvs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice), "vs");
    ck(cudaMemcpy(dk, kcur.data(), kcur.size() * 4, cudaMemcpyHostToDevice), "k");
    ck(cudaMemcpy(dv, vcur.data(), vcur.size() * 4, cudaMemcpyHostToDevice), "v");
    k::inkling2_conv4_save(dks, dvs, dk, dv, 3, 5, 2, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> ks2(ks.size()), vs2(vs.size());
    ck(cudaMemcpy(ks2.data(), dks, ks.size() * 4, cudaMemcpyDeviceToHost), "ks2");
    ck(cudaMemcpy(vs2.data(), dvs, vs.size() * 4, cudaMemcpyDeviceToHost), "vs2");
    bool ok = true;
    for (size_t i = 0; i < ks.size(); ++i) {
        const bool slot = (i / (8 * 128)) == (size_t)3 * 3 + 2;
        if (slot) ok = ok && ks2[i] == kcur[i % (8 * 128)] && vs2[i] == vcur[i % (8 * 128)];
        else ok = ok && ks2[i] == ks[i] && vs2[i] == vs[i];
    }
    std::printf("  conv4_save visit=3 slot=2: %s (other visits/slots untouched)\n", ok ? "BITWISE OK" : "FAIL");
    if (!ok) ++g_fail;
    cudaFree(dks); cudaFree(dvs); cudaFree(dk); cudaFree(dv);
}

void test_profiles_gemm() {
    std::mt19937 rng(22); std::normal_distribution<float> nd(0.f, 1.f);
    const int rows = 24;
    std::vector<float> r(rows * 16);
    for (auto& v : r) v = nd(rng);
    std::vector<float> rel(16 * 1024);
    for (auto& v : rel) v = nd(rng) * 0.5f;
    std::vector<uint16_t> rel16(16 * 1024), out(rows * 1024);
    for (int i = 0; i < 16 * 1024; ++i) rel16[i] = f16_from_f32(rel[i]);
    float* dr = dalloc<float>(r.size());
    uint16_t* drel = dalloc<uint16_t>(rel16.size()); uint16_t* dout = dalloc<uint16_t>(out.size());
    ck(cudaMemcpy(dr, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "r");
    ck(cudaMemcpy(drel, rel16.data(), rel16.size() * 2, cudaMemcpyHostToDevice), "rel");
    k::inkling2_profiles_gemm(dr, drel, dout, rows, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost), "out");
    double max_ad = 0; int bad = 0;
    for (int idx = 0; idx < rows * 1024; ++idx) {
        const int h = idx >> 10, dist = idx & 1023;
        double gold = 0.0;
        for (int i = 0; i < 16; ++i) gold += (double)r[h * 16 + i] * (double)f32_from_f16(rel16[i * 1024 + dist]);
        const double got = f32_from_f16(out[idx]);
        const double ad = std::fabs(got - gold);
        max_ad = std::max(max_ad, ad);
        if (ad > 4e-3 * std::max(1.0, std::fabs(gold))) { bad++; if (bad <= 3) std::printf("    idx %d got %.6f gold %.6f\n", idx, got, gold); }
    }
    std::printf("  profiles_gemm 24x16 @ 16x1024: max|d|=%.2e bad=%d %s\n", max_ad, bad, bad ? "FAIL" : "OK");
    if (bad) ++g_fail;
    cudaFree(dr); cudaFree(drel); cudaFree(dout);
}

// host gold for one visit (shared KV data), same math as inkling2_attn_parity's gold_attention
std::vector<double> gold_visit(const std::vector<float>& q_f32,
                               const std::vector<float>& rel, const std::vector<float>& s_r,
                               const std::vector<float>& sink, const std::vector<uint16_t>& gate,
                               const std::vector<KvPageQ8SoA>& pages, const std::vector<int>& page_of,
                               int q_pos, bool is_swa) {
    std::vector<double> out(24 * 128, 0.0);
    const int j_end = q_pos + 1;
    const int j_start = is_swa ? std::max(0, q_pos - 1023) : 0;
    const int near_start = std::max(j_start, j_end - 1024);
    for (int h = 0; h < 24; ++h) {
        const int kv_h = h / 3;
        double m = -INFINITY, l = 0.0;
        std::vector<double> acc(128, 0.0);
        for (int pos = j_start; pos < j_end; ++pos) {
            const int p = page_of[pos >> 6], t = pos & 63;
            double score = 0.0;
            for (int b = 0; b < 4; ++b) {
                double s = 0.0;
                for (int j = 0; j < 32; ++j) {
                    const int dim = b * 32 + j, word = dim >> 2, byte = dim & 3;
                    const int8_t kc = (int8_t)((pages[p].k_qs[kv_h][t][word] >> (8 * byte)) & 0xff);
                    s += (double)kc * (double)q_f32[h * 128 + dim];
                }
                score += s * (double)f32_from_f16(pages[p].k_d[kv_h][t][b]);
            }
            if (pos >= near_start) {
                const int dist = q_pos - pos;
                double rb = 0.0;
                for (int i = 0; i < 16; ++i) rb += (double)s_r[h * 16 + i] * (double)rel[i * 1024 + dist];
                score += rb;
            }
            const double m_new = std::max(m, score);
            const double alpha = std::exp(m - m_new), pr = std::exp(score - m_new);
            m = m_new; l = l * alpha + pr;
            for (int dim = 0; dim < 128; ++dim) {
                const int word = dim >> 2, byte = dim & 3, b = dim / 32;
                const int8_t vc = (int8_t)((pages[p].v_qs[kv_h][t][word] >> (8 * byte)) & 0xff);
                acc[dim] = acc[dim] * alpha + pr * (double)f32_from_f16(pages[p].v_d[kv_h][t][b]) * vc;
            }
        }
        const double lse = m + std::log(l);
        const double sink_scale = 1.0 / (1.0 + std::exp((double)sink[h] - lse));
        const double inv = sink_scale / l;
        for (int dim = 0; dim < 128; ++dim) {
            const double g = 1.0 / (1.0 + std::exp(-(double)f32_from_f16(gate[h * 128 + dim])));
            out[h * 128 + dim] = acc[dim] * inv * g;
        }
    }
    return out;
}

// ring gold needs virtual page -> ring slot; the kernel maps p -> ring_page_of[p & 15]
std::vector<int> ring_page_of_for(const std::vector<int>& ring_page_of) {
    std::vector<int> m(17);
    for (int p = 0; p <= 16; ++p) m[p] = ring_page_of[p & 15];
    return m;
}

void test_visit_loop() {
    const int q_pos = 1050, splits = 3;    // spec ring-wrap case for the SWA visits
    std::mt19937 rng(33); std::normal_distribution<float> nd(0.f, 1.f);
    // shared KV data: one full set of pages (17) + one ring (16); per-visit tables point into them
    const int n_pos = q_pos + 1;
    std::vector<KvPageQ8SoA> full_pages((n_pos + 63) >> 6), ring_pages(16);
    std::memset(full_pages.data(), 0, full_pages.size() * sizeof(KvPageQ8SoA));
    std::memset(ring_pages.data(), 0, ring_pages.size() * sizeof(KvPageQ8SoA));
    std::vector<float> kraw((size_t)8 * n_pos * 128), vraw((size_t)8 * n_pos * 128);
    for (auto& v : kraw) v = nd(rng) * 3.f;
    for (auto& v : vraw) v = nd(rng) * 3.f;
    auto fill_slot = [&](KvPageQ8SoA& page, int kh, int t, const float* kcur, const float* vcur) {
        for (int side = 0; side < 2; ++side)
            for (int b = 0; b < 4; ++b) {
                int32_t codes[32]; uint16_t sc;
                quant_q8_0_block((side ? vcur : kcur) + kh * 128 + b * 32, 32, codes, &sc);
                for (int j = 0; j < 32; ++j) {
                    const int dim = b * 32 + j, word = dim >> 2, byte = dim & 3;
                    auto& cell = side ? page.v_qs[kh][t][word] : page.k_qs[kh][t][word];
                    if (byte == 0) cell = 0;
                    cell |= (uint32_t)(uint8_t)codes[j] << (8 * byte);
                }
                (side ? page.v_d[kh][t][b] : page.k_d[kh][t][b]) = sc;
            }
    };
    std::vector<int> full_page_of(full_pages.size()), ring_page_of(16);
    for (size_t p = 0; p < full_pages.size(); ++p) full_page_of[p] = (int)p;
    for (int p = 0; p < 16; ++p) ring_page_of[p] = (p * 7 + 3) % 16;
    // positions 0..1049 pre-filled (the driver writes q_pos itself); ring keeps the last 16 pages
    for (int pos = 0; pos < q_pos; ++pos) {
        for (int kh = 0; kh < 8; ++kh)
            fill_slot(full_pages[pos >> 6], kh, pos & 63, &kraw[(size_t)pos * 8 * 128], &vraw[(size_t)pos * 8 * 128]);
        if (pos >= q_pos - 1023) {
            const int rp = (pos >> 6) & 15, rt = pos & 63;
            for (int kh = 0; kh < 8; ++kh)
                fill_slot(ring_pages[ring_page_of[rp]], kh, rt, &kraw[(size_t)pos * 8 * 128], &vraw[(size_t)pos * 8 * 128]);
        }
    }
    // hmm: fill_slot above wrote kh=0 twice for full pages (harmless, identical); keep for clarity
    // per-visit q/rel/s_r/sink/gate
    std::vector<float> vq(48 * 24 * 128, 0.f), vsr(48 * 24 * 16), vsink(48 * 24);
    std::vector<uint16_t> vrel(48 * 16 * 1024), vgate(48 * 24 * 128);
    std::vector<float> rel_raw(48 * 16 * 1024);
    for (int v = 0; v < 48; ++v) {
        for (int h = 0; h < 24; ++h) {
            std::vector<float> qraw(128);
            for (auto& x : qraw) x = nd(rng) * 4.f;
            for (int dim = 0; dim < 128; ++dim) vq[((size_t)v * 24 + h) * 128 + dim] = qraw[dim];
            vsink[(size_t)v * 24 + h] = -5.f + 20.f * ((v * 24 + h) % 48) / 48.f;
            for (int dim = 0; dim < 128; ++dim) vgate[((size_t)v * 24 + h) * 128 + dim] = f16_from_f32(nd(rng));
        }
        for (int i = 0; i < 16 * 1024; ++i) {
            const float rv = nd(rng) * 0.5f;
            vrel[(size_t)v * 16 * 1024 + i] = f16_from_f32(rv);
            rel_raw[(size_t)v * 16 * 1024 + i] = rv;
        }
        for (size_t i = (size_t)v * 24 * 16; i < (size_t)(v + 1) * 24 * 16; ++i) vsr[i] = nd(rng);
    }
    // NOTE: rel_raw stores the pre-f16 values; the gold must use the f16-rounded rel (device value)
    for (size_t i = 0; i < vrel.size(); ++i) rel_raw[i] = f32_from_f16(vrel[i]);

    // upload: pages, per-visit pointer tables, inputs
    KvPageQ8SoA* d_full = dalloc<KvPageQ8SoA>(full_pages.size());
    KvPageQ8SoA* d_ring = dalloc<KvPageQ8SoA>(ring_pages.size());
    ck(cudaMemcpy(d_full, full_pages.data(), full_pages.size() * sizeof(KvPageQ8SoA), cudaMemcpyHostToDevice), "fp");
    ck(cudaMemcpy(d_ring, ring_pages.data(), ring_pages.size() * sizeof(KvPageQ8SoA), cudaMemcpyHostToDevice), "rp");
    std::vector<const KvPageQ8SoA*> table_full(full_pages.size()), table_ring(16);
    for (size_t p = 0; p < full_pages.size(); ++p) table_full[p] = d_full + full_page_of[p];
    for (int p = 0; p < 16; ++p) table_ring[p] = d_ring + ring_page_of[p];
    auto* d_tbl_full = dalloc<const KvPageQ8SoA*>(table_full.size());
    auto* d_tbl_ring = dalloc<const KvPageQ8SoA*>(table_ring.size());
    ck(cudaMemcpy(d_tbl_full, table_full.data(), table_full.size() * 8, cudaMemcpyHostToDevice), "tf");
    ck(cudaMemcpy(d_tbl_ring, table_ring.data(), table_ring.size() * 8, cudaMemcpyHostToDevice), "tr");
    auto* d_tables = dalloc<const KvPageQ8SoA*>(48);
    {
        std::vector<const KvPageQ8SoA*> tv(48);
        for (int v = 0; v < 48; ++v) tv[v] = (k::inkling2_visit_is_full(v) ? (const KvPageQ8SoA*)d_tbl_full : (const KvPageQ8SoA*)d_tbl_ring);
        ck(cudaMemcpy(d_tables, tv.data(), 48 * 8, cudaMemcpyHostToDevice), "tables");
    }
    float* dvq = dalloc<float>(vq.size());
    float* dvsr = dalloc<float>(vsr.size()), * dvsink = dalloc<float>(vsink.size());
    uint16_t* dvrel = dalloc<uint16_t>(vrel.size()), * dvgate = dalloc<uint16_t>(vgate.size());
    uint16_t* dout = dalloc<uint16_t>(48 * 24 * 128);
    float* dparts = dalloc<float>((size_t)24 * splits * (2 + 128));
    uint16_t* dprof = dalloc<uint16_t>(24 * 1024);
    float* dck = dalloc<float>(48 * 3 * 8 * 128), * dcv = dalloc<float>(48 * 3 * 8 * 128);
    ck(cudaMemset(dck, 0, 48 * 3 * 8 * 128 * 4), "ck0");
    ck(cudaMemset(dcv, 0, 48 * 3 * 8 * 128 * 4), "cv0");
    ck(cudaMemcpy(dvq, vq.data(), vq.size() * 4, cudaMemcpyHostToDevice), "vq");
    ck(cudaMemcpy(dvsr, vsr.data(), vsr.size() * 4, cudaMemcpyHostToDevice), "vsr");
    ck(cudaMemcpy(dvsink, vsink.data(), vsink.size() * 4, cudaMemcpyHostToDevice), "vsink");
    ck(cudaMemcpy(dvrel, vrel.data(), vrel.size() * 2, cudaMemcpyHostToDevice), "vrel");
    ck(cudaMemcpy(dvgate, vgate.data(), vgate.size() * 2, cudaMemcpyHostToDevice), "vgate");
    std::vector<float> kcur_tok(8 * 128), vcur_tok(8 * 128);
    for (auto& x : kcur_tok) x = nd(rng) * 3.f;
    for (auto& x : vcur_tok) x = nd(rng) * 3.f;
    float* dk_cur = dalloc<float>(8 * 128), * dv_cur = dalloc<float>(8 * 128);
    ck(cudaMemcpy(dk_cur, kcur_tok.data(), 8 * 128 * 4, cudaMemcpyHostToDevice), "kc");
    ck(cudaMemcpy(dv_cur, vcur_tok.data(), 8 * 128 * 4, cudaMemcpyHostToDevice), "vc");

    k::Inkling2VisitInputs in{};
    in.q_f32 = dvq; in.rel_table = dvrel; in.s_r = dvsr; in.sink = dvsink;
    in.gate = dvgate; in.page_ptr_tables = (const k::KvPageQ8SoA* const* const*)d_tables;
    in.conv4_k = dck; in.conv4_v = dcv;
    k::inkling2_decode_visit_step(in, dout, dparts, dprof, dk_cur, dv_cur, q_pos, splits, nullptr);
    ck(cudaGetLastError(), "visit launch");
    ck(cudaDeviceSynchronize(), "visit sync");
    std::vector<uint16_t> out(48 * 24 * 128);
    ck(cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost), "vout");

    // gold: mirror the driver's writes (q_pos into both full and ring pages) then attend
    auto full_gold_pages = full_pages, ring_gold_pages = ring_pages;
    for (int kh = 0; kh < 8; ++kh) {
        fill_slot(full_gold_pages[q_pos >> 6], kh, q_pos & 63, kcur_tok.data(), vcur_tok.data());
        fill_slot(ring_gold_pages[ring_page_of[(q_pos >> 6) & 15]], kh, q_pos & 63, kcur_tok.data(), vcur_tok.data());
    }
    double max_ad = 0; int bad = 0;
    for (int v = 0; v < 48; ++v) {
        const bool full = k::inkling2_visit_is_full(v);
        const auto gold = gold_visit(std::vector<float>(vq.begin() + (size_t)v * 24 * 128, vq.begin() + (size_t)(v + 1) * 24 * 128),
                                     std::vector<float>(rel_raw.begin() + (size_t)v * 16 * 1024, rel_raw.begin() + (size_t)(v + 1) * 16 * 1024),
                                     std::vector<float>(vsr.begin() + (size_t)v * 24 * 16, vsr.begin() + (size_t)(v + 1) * 24 * 16),
                                     std::vector<float>(vsink.begin() + (size_t)v * 24, vsink.begin() + (size_t)(v + 1) * 24),
                                     std::vector<uint16_t>(vgate.begin() + (size_t)v * 24 * 128, vgate.begin() + (size_t)(v + 1) * 24 * 128),
                                     full ? full_gold_pages : ring_gold_pages,
                                     full ? full_page_of : ring_page_of_for(ring_page_of), q_pos, !full);
        for (size_t i = 0; i < 24 * 128; ++i) {
            const double got = f32_from_f16(out[(size_t)v * 24 * 128 + i]), want = gold[i];
            const double ad = std::fabs(got - want);
            if (ad > 4e-3 && ad > 4e-3 * std::fabs(want)) { bad++; if (bad <= 5) std::printf("    v=%d h=%zu dim=%zu got %.5f want %.5f\n", v, i / 128, i % 128, got, want); }
            max_ad = std::max(max_ad, ad);
        }
    }
    std::printf("  visit loop q_pos=%d splits=%d (8 full + 40 SWA, ring wrap): max|d|=%.2e bad=%d %s\n",
                q_pos, splits, max_ad, bad, bad ? "FAIL" : "OK");
    if (bad) ++g_fail;

    // batched driver: identical math, 5 launches - outputs must match the sequential run BITWISE
    {
        float* dparts48 = dalloc<float>((size_t)48 * 24 * splits * (2 + 128));
        uint16_t* dprof48 = dalloc<uint16_t>(48 * 24 * 1024);
        float* dck2 = dalloc<float>(48 * 3 * 8 * 128);
        float* dcv2 = dalloc<float>(48 * 3 * 8 * 128);
        ck(cudaMemset(dck2, 0, 48 * 3 * 8 * 128 * 4), "ck20");
        ck(cudaMemset(dcv2, 0, 48 * 3 * 8 * 128 * 4), "cv20");
        k::Inkling2VisitInputs in2 = in;
        in2.conv4_k = dck2; in2.conv4_v = dcv2;
        uint16_t* dout2 = dalloc<uint16_t>(48 * 24 * 128);
        k::inkling2_decode_visit_step_batched(in2, dout2, dparts48, dprof48, dk_cur, dv_cur, q_pos, splits, nullptr);
        ck(cudaGetLastError(), "batched launch");
        ck(cudaDeviceSynchronize(), "batched sync");
        std::vector<uint16_t> out2(48 * 24 * 128);
        ck(cudaMemcpy(out2.data(), dout2, out2.size() * 2, cudaMemcpyDeviceToHost), "vout2");
        int nbits = 0;
        for (size_t i = 0; i < out2.size(); ++i) nbits += (out2[i] != out[i]);
        std::vector<float> ck_h2(48 * 3 * 8 * 128);
        ck(cudaMemcpy(ck_h2.data(), dck2, ck_h2.size() * 4, cudaMemcpyDeviceToHost), "ck2r");
        const int slot2 = q_pos % 3;
        bool cok2 = true;
        for (int v = 0; v < 48 && cok2; ++v)
            for (int i = 0; i < 8 * 128; ++i)
                cok2 = cok2 && ck_h2[((size_t)v * 3 + slot2) * 8 * 128 + i] == kcur_tok[i];
        std::printf("  batched visit step (5 launches): %d/%zu fp16 outputs differ from sequential, conv4 rings %s\n",
                    nbits, out2.size(), cok2 ? "BITWISE OK" : "FAIL");
        if (nbits != 0 || !cok2) ++g_fail;
        cudaFree(dparts48); cudaFree(dprof48); cudaFree(dck2); cudaFree(dcv2); cudaFree(dout2);
    }

    // conv4 rings: every visit's slot q_pos%3 must hold the raw current K/V
    std::vector<float> ck_h(48 * 3 * 8 * 128);
    ck(cudaMemcpy(ck_h.data(), dck, ck_h.size() * 4, cudaMemcpyDeviceToHost), "ck");
    const int slot = q_pos % 3;
    bool cok = true;
    for (int v = 0; v < 48 && cok; ++v)
        for (int i = 0; i < 8 * 128; ++i)
            cok = cok && ck_h[((size_t)v * 3 + slot) * 8 * 128 + i] == kcur_tok[i];
    std::printf("  conv4 rings after visit loop: %s\n", cok ? "BITWISE OK (all 48 visits, slot q_pos%%3)" : "FAIL");
    if (!cok) ++g_fail;

    cudaFree(d_full); cudaFree(d_ring); cudaFree((void*)d_tbl_full); cudaFree((void*)d_tbl_ring);
    cudaFree((void*)d_tables); cudaFree(dvq); cudaFree(dvsr); cudaFree(dvsink);
    cudaFree(dvrel); cudaFree(dvgate); cudaFree(dout); cudaFree(dparts); cudaFree(dprof);
    cudaFree(dck); cudaFree(dcv); cudaFree(dk_cur); cudaFree(dv_cur);
}

void test_nvfp4_gemv() {
    std::mt19937 rng(44); std::normal_distribution<float> nd(0.f, 1.f);
    for (int K : {2304, 1152}) {
        const int N = 96, E = 2, nblk = K / 64, M = 4;
        std::vector<k::Inkling2Nvfp4Block> w((size_t)E * N * nblk);
        for (auto& b : w) {
            // ue4m3 scales are UNSIGNED codes 0x00..0x7E (0x7F = NaN): bit 7 never exists in the
            // format - a set sign bit would flip the Formel-1 fp16 decode. Two converter invariants
            // pinned here: codes <= 0x7E, and 0x7F rejected (ggml dequant maps it to 0, the kernel
            // keeps the nominal value; real Inkling tensors carry none - bitlab C8a).
            for (int i = 0; i < 4; ++i) b.d[i] = rng() % 0x7F;
            for (int i = 0; i < 32; ++i) b.qs[i] = rng() & 0xff;
        }
        std::vector<float> x((size_t)M * K), sidecar{0.031f, 0.127f};
        for (auto& v : x) v = nd(rng);
        // q8_0 activations (host reference quantization, same as the pinned writer semantics)
        struct Q8B { uint16_t d; int8_t qs[32]; };
        std::vector<Q8B> xq((size_t)M * K / 32);
        for (int m = 0; m < M; ++m)
            for (int blk = 0; blk < K / 32; ++blk) {
                int32_t codes[32]; uint16_t sc;
                quant_q8_0_block(x.data() + (size_t)m * K + blk * 32, 32, codes, &sc);
                xq[(size_t)m * K / 32 + blk].d = sc;
                for (int i = 0; i < 32; ++i) xq[(size_t)m * K / 32 + blk].qs[i] = (int8_t)codes[i];
            }
        auto* dw = dalloc<k::Inkling2Nvfp4Block>(w.size());
        auto* dxq = dalloc<Q8B>(xq.size());
        float* dsc = dalloc<float>(2), * dout = dalloc<float>((size_t)E * M * N);
        ck(cudaMemcpy(dw, w.data(), w.size() * sizeof(k::Inkling2Nvfp4Block), cudaMemcpyHostToDevice), "w");
        ck(cudaMemcpy(dxq, xq.data(), xq.size() * sizeof(Q8B), cudaMemcpyHostToDevice), "xq");
        ck(cudaMemcpy(dsc, sidecar.data(), 8, cudaMemcpyHostToDevice), "sc");
        for (int m : {1, 2, 3, 4}) {
            k::inkling2_nvfp4_gemv(dw, dxq, dsc, dout, E, N, K, m, nullptr);
            ck(cudaDeviceSynchronize(), "gemv sync");
            std::vector<float> out((size_t)E * m * N);
            ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "gemv out");
            // gold: exact integer sub-block dots, double accumulation (bitlab-verified semantics)
            double maxrel = 0; int bad = 0;
            for (int e = 0; e < E; ++e)
                for (int mi = 0; mi < m; ++mi)
                    for (int n = 0; n < N; ++n) {
                        double acc = 0.0;
                        const k::Inkling2Nvfp4Block* row = w.data() + ((size_t)e * N + n) * nblk;
                        for (int b = 0; b < nblk; ++b)
                            for (int s = 0; s < 4; ++s) {
                                long dot = 0;
                                const Q8B& y = xq[(size_t)mi * (K / 32) + 2 * b + (s >> 1)];
                                const int off = (s & 1) * 16;
                                for (int j = 0; j < 8; ++j) {
                                    const uint8_t qv = row[b].qs[s * 8 + j];
                                    const int kv_lo = ((qv) & 8) ? -LUT2[qv & 7] : LUT2[qv & 7];
                                    const int kv_hi = ((qv >> 4) & 8) ? -LUT2[(qv >> 4) & 7] : LUT2[(qv >> 4) & 7];
                                    dot += (long)y.qs[off + j] * kv_lo + (long)y.qs[off + j + 8] * kv_hi;
                                }
                                acc += (double)dot * ue4m3_val(row[b].d[s]) * 0.5 * (double)f32_from_f16(y.d);
                            }
                        const double want = acc * sidecar[e];
                        const double got = out[((size_t)e * m + mi) * N + n];
                        const double rel = std::fabs(got - want) / std::max(1e-9, std::fabs(want));
                        maxrel = std::max(maxrel, rel);
                        // fp32 accumulation order vs double gold; the integer dots themselves are
                        // exact (K=64 controlled case matches to the digit, bitlab exhaustive C6)
                        if (rel > 1e-4) { bad++; if (bad <= 3) std::printf("    K=%d m=%d e=%d n=%d got %.7f want %.7f\n", K, m, e, n, got, want); }
                    }
            std::printf("  nvfp4_gemv K=%d M=%d: max rel=%.2e bad=%d %s\n", K, m, maxrel, bad, bad ? "FAIL" : "OK");
            if (bad) ++g_fail;
        }
        cudaFree(dw); cudaFree(dxq); cudaFree(dsc); cudaFree(dout);
    }
}

}  // namespace

int main() {
    std::printf("inkling2 orchestration M2c parity (gfx1030)\n");
    // rule checks (host-only)
    int n_full = 0;
    for (int v = 0; v < 48; ++v) n_full += k::inkling2_visit_is_full(v);
    const bool rule_ok = n_full == 8 && !k::inkling2_use_decode_path(33, 20000) && !k::inkling2_use_decode_path(32, 16383)
                      && k::inkling2_use_decode_path(32, 16384) && k::inkling2_use_decode_path(4, 131072);
    std::printf("  rules: 8 full visits = %s, auto-switch = %s\n", n_full == 8 ? "OK" : "FAIL", rule_ok ? "OK" : "FAIL");
    if (!rule_ok || n_full != 8) ++g_fail;
    test_conv4_save();
    test_profiles_gemm();
    test_visit_loop();
    test_nvfp4_gemv();
    std::printf(g_fail ? "RESULT: %d FAILURES\n" : "RESULT: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
