// src/kernels/inkling2_prefill_parity.cpp - M2b: paged FA2 prefill attention vs a host double-gold
// (same bitlab method as inkling2_attn_parity.cpp). Scenarios: short context (no zone 1), long past
// with mixed zone-1/zone-2 pages and the per-query-block zone boundary, SWA prefill with the causal +
// 1024-window masks over ring pages, S_q edge cases (1 / 32 / 33), and past_len=0.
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

struct PreFillData {
    int S_q, past_len;
    std::vector<float> q_f32;        // [S_q][24][128]: the query rows in float
    std::vector<uint16_t> profiles;  // [S_q][24][1024]
    std::vector<float> sink;         // [S_q][24]
    std::vector<uint16_t> gate;      // [S_q][24][128]
    std::vector<KvPageQ8SoA> pages;
    std::vector<int> page_of;        // virtual page -> slot
};

std::vector<double> gold_prefill(const PreFillData& d, bool is_swa) {
    const int S_q = d.S_q, past_len = d.past_len;
    std::vector<double> out((size_t)S_q * 24 * 128, 0.0);
    for (int ql = 0; ql < S_q; ++ql) {
        const int q_pos = past_len + ql;
        const int q_pos_min = past_len;                 // block min = first query of the S_q chunk
        const int j_min = is_swa ? std::max(0, q_pos_min - 1023) : 0;
        for (int h = 0; h < 24; ++h) {
            const int kv_h = h / 3;
            double m = -INFINITY, l = 0.0;
            std::vector<double> acc(128, 0.0);
            for (int pos = j_min; pos <= q_pos; ++pos) {
                const int p = d.page_of[pos >> 6], t = pos & 63;
                double score = 0.0;
                for (int b = 0; b < 4; ++b) {
                    double s = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        const int dim = b * 32 + j, word = dim >> 2, byte = dim & 3;
                        const int8_t kc = (int8_t)((d.pages[p].k_qs[kv_h][t][word] >> (8 * byte)) & 0xff);
                        s += (double)kc * (double)d.q_f32[((size_t)ql * 24 + h) * 128 + dim];
                    }
                    score += s * (double)f32_from_f16(d.pages[p].k_d[kv_h][t][b]);
                }
                const int dist = q_pos - pos;
                if (dist < 0 || (is_swa && dist >= 1024)) continue;   // masked
                if (dist < 1024)
                    score += (double)f32_from_f16(d.profiles[((size_t)ql * 24 + h) * 1024 + dist]);
                const double m_new = std::max(m, score);
                const double alpha = std::exp(m - m_new);
                const double pr = std::exp(score - m_new);
                m = m_new; l = l * alpha + pr;
                for (int dim = 0; dim < 128; ++dim) {
                    const int word = dim >> 2, byte = dim & 3, b = dim / 32;
                    const int8_t vc = (int8_t)((d.pages[p].v_qs[kv_h][t][word] >> (8 * byte)) & 0xff);
                    acc[dim] = acc[dim] * alpha + pr * (double)f32_from_f16(d.pages[p].v_d[kv_h][t][b]) * vc;
                }
            }
            const double lse = m + std::log(l);
            const double sink_scale = 1.0 / (1.0 + std::exp((double)d.sink[(size_t)ql * 24 + h] - lse));
            const double inv_l_sink = sink_scale / l;
            for (int dim = 0; dim < 128; ++dim) {
                const double g = 1.0 / (1.0 + std::exp(-(double)f32_from_f16(d.gate[((size_t)ql * 24 + h) * 128 + dim])));
                out[((size_t)ql * 24 + h) * 128 + dim] = acc[dim] * inv_l_sink * g;
            }
        }
    }
    return out;
}

void run_case(const char* name, int past_len, int S_q, bool is_swa, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int n_pos = past_len + S_q;
    PreFillData d;
    d.S_q = S_q; d.past_len = past_len;
    // pages
    const int n_virtual = (n_pos + 63) >> 6;
    const int n_slots = is_swa ? 16 : n_virtual;
    d.pages.assign(n_slots, KvPageQ8SoA{});
    std::memset(d.pages.data(), 0, d.pages.size() * sizeof(KvPageQ8SoA));
    std::vector<int> slot_of(n_slots);
    for (int i = 0; i < n_slots; ++i) slot_of[i] = (i * 7 + 3) % n_slots;
    d.page_of.resize(n_virtual);
    for (int p = 0; p < n_virtual; ++p) d.page_of[p] = is_swa ? slot_of[p & 15] : slot_of[p];
    std::vector<float> kraw((size_t)8 * n_pos * 128), vraw((size_t)8 * n_pos * 128);
    for (auto& v : kraw) v = nd(rng) * 3.f;
    for (auto& v : vraw) v = nd(rng) * 3.f;
    for (int pos = 0; pos < n_pos; ++pos) {
        const int p = d.page_of[pos >> 6], t = pos & 63;
        for (int kh = 0; kh < 8; ++kh)
            for (int side = 0; side < 2; ++side) {
                const float* cur = side ? &vraw[((size_t)kh * n_pos + pos) * 128] : &kraw[((size_t)kh * n_pos + pos) * 128];
                for (int b = 0; b < 4; ++b) {
                    int32_t codes[32]; uint16_t sc;
                    quant_q8_0_block(cur + b * 32, 32, codes, &sc);
                    for (int j = 0; j < 32; ++j) {
                        const int dim = b * 32 + j, word = dim >> 2, byte = dim & 3;
                        auto& cell = side ? d.pages[p].v_qs[kh][t][word] : d.pages[p].k_qs[kh][t][word];
                        if (byte == 0) cell = 0;
                        cell |= (uint32_t)(uint8_t)codes[j] << (8 * byte);
                    }
                    (side ? d.pages[p].v_d[kh][t][b] : d.pages[p].k_d[kh][t][b]) = sc;
                }
            }
    }
    // queries + profiles + sink + gate
    d.q_f32.assign((size_t)S_q * 24 * 128, 0.f);
    d.profiles.assign((size_t)S_q * 24 * 1024, 0);
    d.sink.assign((size_t)S_q * 24, 0.f);
    d.gate.assign((size_t)S_q * 24 * 128, 0);
    std::vector<float> s_r(16);
    for (int ql = 0; ql < S_q; ++ql)
        for (int h = 0; h < 24; ++h) {
            std::vector<float> qraw(128);
            for (auto& v : qraw) v = nd(rng) * 4.f;
            for (int dim = 0; dim < 128; ++dim) d.q_f32[((size_t)ql * 24 + h) * 128 + dim] = qraw[dim];
            for (auto& v : s_r) v = nd(rng);
            d.sink[(size_t)ql * 24 + h] = -5.f + 20.f * ((ql * 24 + h) % 24) / 24.f;
            for (int dim = 0; dim < 128; ++dim) d.gate[((size_t)ql * 24 + h) * 128 + dim] = f16_from_f32(nd(rng));
        }
    // shared per-chunk rel table (16 rows), profiles = s_r @ rel, fp16-rounded like the scratchpad
    std::vector<float> rel_table(16 * 1024);
    for (auto& v : rel_table) v = nd(rng) * 0.5f;
    for (int ql = 0; ql < S_q; ++ql) {
        std::vector<float> s_r_h(24 * 16);
        for (auto& v : s_r_h) v = nd(rng);
        for (int h = 0; h < 24; ++h)
            for (int dist = 0; dist < 1024; ++dist) {
                double pv = 0.0;
                for (int i = 0; i < 16; ++i) pv += (double)s_r_h[h * 16 + i] * (double)f32_from_f16(f16_from_f32(rel_table[i * 1024 + dist]));
                d.profiles[((size_t)ql * 24 + h) * 1024 + dist] = f16_from_f32((float)pv);
            }
    }

    const auto gold = gold_prefill(d, is_swa);

    // upload + run
    KvPageQ8SoA* d_pages = dalloc<KvPageQ8SoA>(d.pages.size());
    ck(cudaMemcpy(d_pages, d.pages.data(), d.pages.size() * sizeof(KvPageQ8SoA), cudaMemcpyHostToDevice), "pages");
    std::vector<const KvPageQ8SoA*> ptrs(n_virtual);
    for (int p = 0; p < n_virtual; ++p) ptrs[p] = d_pages + d.page_of[p];
    auto* d_ptrs = dalloc<const KvPageQ8SoA*>(n_virtual);
    ck(cudaMemcpy(d_ptrs, ptrs.data(), n_virtual * sizeof(void*), cudaMemcpyHostToDevice), "ptrs");
    float* d_q = dalloc<float>(d.q_f32.size());
    uint16_t* d_prof = dalloc<uint16_t>(d.profiles.size());
    float* d_sink = dalloc<float>(d.sink.size());
    uint16_t* d_gate = dalloc<uint16_t>(d.gate.size());
    uint16_t* d_out = dalloc<uint16_t>((size_t)S_q * 24 * 128);
    ck(cudaMemcpy(d_q, d.q_f32.data(), d.q_f32.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(d_prof, d.profiles.data(), d.profiles.size() * 2, cudaMemcpyHostToDevice), "prof");
    ck(cudaMemcpy(d_sink, d.sink.data(), d.sink.size() * 4, cudaMemcpyHostToDevice), "sink");
    ck(cudaMemcpy(d_gate, d.gate.data(), d.gate.size() * 2, cudaMemcpyHostToDevice), "gate");
    k::inkling2_prefill_attn(d_q, d_prof, d_sink, d_gate, d_ptrs, d_out, past_len, S_q, is_swa, nullptr);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<uint16_t> out((size_t)S_q * 24 * 128);
    ck(cudaMemcpy(out.data(), d_out, out.size() * 2, cudaMemcpyDeviceToHost), "out");

    double max_abs = 0, max_rel = 0; int n_bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double got = f32_from_f16(out[i]), want = gold[i];
        const double ad = std::fabs(got - want);
        const double rd = ad / std::max(1e-9, std::fabs(want));
        max_abs = std::max(max_abs, ad); max_rel = std::max(max_rel, rd);
        if (ad > 4e-3 && rd > 4e-3) { n_bad++; if (n_bad <= 3) std::printf("    [%zu] ql=%zu h=%zu dim=%zu got %.6f want %.6f\n", i, i / (24 * 128), (i / 128) % 24, i % 128, got, want); }
    }
    std::printf("  %-30s past=%5d S_q=%3d swa=%d: max|d|=%.2e max rel=%.2e bad=%d %s\n",
                name, past_len, S_q, (int)is_swa, max_abs, max_rel, n_bad, n_bad ? "FAIL" : "OK");
    if (n_bad) ++g_fail;
    cudaFree(d_pages); cudaFree((void*)d_ptrs); cudaFree(d_q);
    cudaFree(d_prof); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_out);
}

}  // namespace

int main() {
    std::mt19937 rng(777);
    std::printf("inkling2_prefill M2b parity (gfx1030)\n");
    run_case("short ctx, no zone1", 128, 96, false, rng);
    run_case("mixed zones", 2080, 64, false, rng);
    run_case("long past 16K+ chunk", 16384, 32, false, rng);
    run_case("single query", 500, 1, false, rng);
    run_case("exact block S_q=32", 320, 32, false, rng);
    run_case("ragged S_q=33", 320, 33, false, rng);
    run_case("zero past", 0, 8, false, rng);
    run_case("SWA ring causal", 1000, 64, true, rng);
    run_case("SWA past 4096", 4096, 64, true, rng);
    std::printf(g_fail ? "RESULT: %d FAILURES\n" : "RESULT: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
