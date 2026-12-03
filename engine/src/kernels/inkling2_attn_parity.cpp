// src/kernels/inkling2_attn_parity.cpp - M2a: KvPageQ8SoA + split-K two-zone decode attention vs a
// host double-gold (bitlab method: exact integer dp4a dots, double softmax, fp16 outputs compared with
// quantization-aware tolerance). Scenarios: full attention with a non-identity page table, split-K
// invariance (splits=1 vs 4), the SWA-1024 ring-wrap case from the spec (q_pos=1050, page 0 holding
// pos 27..63 and 1024..1050 simultaneously), the zone boundary at dist 1023/1024, q_pos=0, and the
// KV writer's Q8_0 codes/scales bitwise.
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

uint16_t f16_from_f32(float f) {
    // round-to-nearest-even f32->f16 (values here are ordinary magnitudes)
    __half h = __float2half(f);
    return *reinterpret_cast<uint16_t*>(&h);
}
float f32_from_f16(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }

// host Q8_0 quantization of one 32-dim block, mirroring the kernel exactly (float math, fp16-rounded scale)
void quant_q8_0_block(const float* x, int n, int32_t* codes_out, uint16_t* scale_out) {
    float amax = 0.f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float sc_f = amax > 0.f ? amax / 127.f : 0.f;
    const uint16_t sh = f16_from_f32(sc_f);
    const float sc = f32_from_f16(sh);
    for (int i = 0; i < n; ++i) {
        const int code = sc > 0.f ? (int)std::min(127.f, std::max(-127.f, std::nearbyint(x[i] / sc))) : 0;
        codes_out[i] = code;
    }
    *scale_out = sh;
}

struct CaseData {
    // host-side everything
    std::vector<float> q_raw;            // [24][128]
    std::vector<float> q_f32;            // [24][128]: the query row the scorer takes, in float
    std::vector<float> k_raw, v_raw;     // [8][max_pos+1][128]
    std::vector<uint16_t> rel_table;     // [16][1024]
    std::vector<float> s_r;              // [24][16]
    std::vector<float> sink;             // [24]
    std::vector<uint16_t> gate;          // [24][128]
};

// gold: single sequential online-softmax over positions [j_start, j_end), double math
std::vector<double> gold_attention(const CaseData& d, int q_pos, bool is_swa, const std::vector<KvPageQ8SoA>& pages,
                                   const std::vector<int>& page_of) {
    std::vector<double> out(24 * 128, 0.0);
    for (int h = 0; h < 24; ++h) {
        const int kv_h = h / 3;
        const int j_end = q_pos + 1;
        const int j_start = is_swa ? std::max(0, q_pos - 1023) : 0;
        const int near_start = std::max(j_start, j_end - 1024);
        double m = -INFINITY, l = 0.0;
        std::vector<double> acc(128, 0.0);
        for (int pos = j_start; pos < j_end; ++pos) {
            const int p = page_of[pos >> 6], t = pos & 63;
            double score = 0.0;
            for (int b = 0; b < 4; ++b) {
                double s = 0.0;
                for (int j = 0; j < 32; ++j) {
                    const int dim = b * 32 + j;
                    const int word = dim >> 2, byte = dim & 3;
                    const int8_t kc = (int8_t)((pages[p].k_qs[kv_h][t][word] >> (8 * byte)) & 0xff);
                    s += (double)kc * (double)d.q_f32[h * 128 + dim];
                }
                score += s * (double)f32_from_f16(pages[p].k_d[kv_h][t][b]);
            }
            if (pos >= near_start) {
                const int dist = q_pos - pos;
                double rb = 0.0;
                for (int i = 0; i < 16; ++i) rb += (double)d.s_r[h * 16 + i] * (double)f32_from_f16(d.rel_table[i * 1024 + dist]);
                score += rb;
            }
            const double m_new = std::max(m, score);
            const double alpha = std::exp(m - m_new);
            const double pr = std::exp(score - m_new);
            m = m_new; l = l * alpha + pr;
            for (int dim = 0; dim < 128; ++dim) {
                const int word = dim >> 2, byte = dim & 3, b = dim / 32;
                const int8_t vc = (int8_t)((pages[p].v_qs[kv_h][t][word] >> (8 * byte)) & 0xff);
                const double pv = pr * (double)f32_from_f16(pages[p].v_d[kv_h][t][b]);
                acc[dim] = acc[dim] * alpha + pv * vc;
            }
        }
        const double lse = l > 0.0 ? m + std::log(l) : -INFINITY;
        const double sink_scale = 1.0 / (1.0 + std::exp((double)d.sink[h] - lse));
        const double inv_l_sink = l > 0.0 ? sink_scale / l : 0.0;
        for (int dim = 0; dim < 128; ++dim) {
            const double g = 1.0 / (1.0 + std::exp(-(double)f32_from_f16(d.gate[h * 128 + dim])));
            out[h * 128 + dim] = acc[dim] * inv_l_sink * g;
        }
    }
    return out;
}

// build host pages from raw k/v (positions [0, n_pos)) via the pinned Q8_0 semantics; page_of maps
// virtual page -> slot in `pages` (full: identity into a permutation; swa: ring of 16)
void build_pages(const CaseData& d, int n_pos, bool is_swa, std::vector<KvPageQ8SoA>& pages, std::vector<int>& page_of) {
    const int n_virtual = (n_pos + 63) >> 6;
    const int n_slots = is_swa ? 16 : n_virtual;
    pages.assign(n_slots, KvPageQ8SoA{});
    std::memset(pages.data(), 0, pages.size() * sizeof(KvPageQ8SoA));
    std::vector<int> slot_of(n_slots);
    for (int i = 0; i < n_slots; ++i) slot_of[i] = (i * 7 + 3) % n_slots;   // non-identity permutation
    page_of.resize(n_virtual);
    for (int p = 0; p < n_virtual; ++p) page_of[p] = is_swa ? slot_of[p & 15] : slot_of[p];
    for (int pos = 0; pos < n_pos; ++pos) {
        const int p = page_of[pos >> 6], t = pos & 63;
        for (int kv_h = 0; kv_h < 8; ++kv_h)
            for (int side = 0; side < 2; ++side) {
                const float* cur = side ? &d.v_raw[((size_t)kv_h * (n_pos) + pos) * 128] : &d.k_raw[((size_t)kv_h * (n_pos) + pos) * 128];
                for (int b = 0; b < 4; ++b) {
                    int32_t codes[32]; uint16_t sc;
                    quant_q8_0_block(cur + b * 32, 32, codes, &sc);
                    for (int j = 0; j < 32; ++j) {
                        const int dim = b * 32 + j, word = dim >> 2, byte = dim & 3;
                        auto& cell = side ? pages[p].v_qs[kv_h][t][word] : pages[p].k_qs[kv_h][t][word];
                        if (byte == 0) cell = 0;
                        cell |= (uint32_t)(uint8_t)codes[j] << (8 * byte);
                    }
                    (side ? pages[p].v_d[kv_h][t][b] : pages[p].k_d[kv_h][t][b]) = sc;
                }
            }
    }
}

void run_case(const char* name, int q_pos, bool is_swa, int splits, std::mt19937& rng, float q_scale_mul = 1.0f) {
    std::normal_distribution<float> nd(0.f, 1.f);
    CaseData d;
    d.q_raw.resize(24 * 128);
    for (auto& v : d.q_raw) v = nd(rng) * 4.f;
    d.k_raw.resize((size_t)8 * (q_pos + 1) * 128);
    d.v_raw.resize((size_t)8 * (q_pos + 1) * 128);
    for (auto& v : d.k_raw) v = nd(rng) * 3.f;
    for (auto& v : d.v_raw) v = nd(rng) * 3.f;
    d.rel_table.resize(16 * 1024);
    for (auto& v : d.rel_table) v = f16_from_f32(nd(rng) * 0.5f);
    d.s_r.resize(24 * 16);
    for (auto& v : d.s_r) v = nd(rng);
    d.sink.resize(24);
    for (int h = 0; h < 24; ++h) d.sink[h] = -5.f + 20.f * (h / 24.f);
    d.gate.resize(24 * 128);
    for (auto& v : d.gate) v = f16_from_f32(nd(rng));
    // the query row in float (scaled as the caller asks)
    d.q_f32.assign(24 * 128, 0.f);
    for (size_t i = 0; i < d.q_f32.size(); ++i) d.q_f32[i] = d.q_raw[i] * q_scale_mul;

    std::vector<KvPageQ8SoA> pages;
    std::vector<int> page_of;
    build_pages(d, q_pos + 1, is_swa, pages, page_of);
    const auto gold = gold_attention(d, q_pos, is_swa, pages, page_of);

    // upload
    KvPageQ8SoA* d_pages = dalloc<KvPageQ8SoA>(pages.size());
    ck(cudaMemcpy(d_pages, pages.data(), pages.size() * sizeof(KvPageQ8SoA), cudaMemcpyHostToDevice), "pages");
    const int n_virtual = (q_pos + 64) >> 6;
    std::vector<const KvPageQ8SoA*> ptrs(n_virtual);
    for (int p = 0; p < n_virtual; ++p) ptrs[p] = d_pages + page_of[p];
    auto* d_ptr_raw = dalloc<const KvPageQ8SoA*>(n_virtual);
    ck(cudaMemcpy(d_ptr_raw, ptrs.data(), n_virtual * sizeof(void*), cudaMemcpyHostToDevice), "ptrs");
    float* d_q = dalloc<float>(24 * 128);
    uint16_t* d_rel = dalloc<uint16_t>(16 * 1024);
    float* d_sr = dalloc<float>(24 * 16);
    float* d_sink = dalloc<float>(24);
    uint16_t* d_gate = dalloc<uint16_t>(24 * 128);
    uint16_t* d_out = dalloc<uint16_t>(24 * 128);
    float *d_pm = dalloc<float>(24 * splits), *d_pl = dalloc<float>(24 * splits), *d_pa = dalloc<float>((size_t)24 * splits * 128);
    ck(cudaMemcpy(d_q, d.q_f32.data(), d.q_f32.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(d_rel, d.rel_table.data(), d.rel_table.size() * 2, cudaMemcpyHostToDevice), "rel");
    ck(cudaMemcpy(d_sr, d.s_r.data(), d.s_r.size() * 4, cudaMemcpyHostToDevice), "sr");
    ck(cudaMemcpy(d_sink, d.sink.data(), d.sink.size() * 4, cudaMemcpyHostToDevice), "sink");
    ck(cudaMemcpy(d_gate, d.gate.data(), d.gate.size() * 2, cudaMemcpyHostToDevice), "gate");

    k::inkling2_attn_decode(d_q, d_rel, d_sr, d_sink, d_gate, d_ptr_raw, d_out,
                            d_pm, d_pl, d_pa, q_pos, q_pos + 1, is_swa, splits, nullptr);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<uint16_t> out(24 * 128);
    ck(cudaMemcpy(out.data(), d_out, out.size() * 2, cudaMemcpyDeviceToHost), "out");

    double max_abs = 0, max_rel = 0; int n_bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double got = f32_from_f16(out[i]), want = gold[i];
        const double ad = std::fabs(got - want);
        const double rd = ad / std::max(1e-9, std::fabs(want));
        max_abs = std::max(max_abs, ad); max_rel = std::max(max_rel, rd);
        // tolerance: fp16 output grid (~1e-3 rel) + float-vs-double softmax drift
        if (ad > 3e-3 && rd > 3e-3) { n_bad++; if (n_bad <= 3) std::printf("    [%zu] h=%zu dim=%zu got %.6f want %.6f\n", i, i / 128, i % 128, got, want); }
    }
    std::printf("  %-34s q_pos=%5d swa=%d splits=%d: max|d|=%.2e max rel=%.2e bad=%d %s\n",
                name, q_pos, (int)is_swa, splits, max_abs, max_rel, n_bad, n_bad ? "FAIL" : "OK");
    if (n_bad) ++g_fail;
    cudaFree(d_pages); cudaFree((void*)d_ptr_raw); cudaFree(d_q); cudaFree(d_rel);
    cudaFree(d_sr); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_out);
    cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pa);
}

void writer_test(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int n_pos = 70;   // crosses a page boundary, ring wrap for swa
    for (int is_swa = 0; is_swa <= 1; ++is_swa) {
        const int n_slots = is_swa ? 16 : 2;
        std::vector<KvPageQ8SoA> host(n_slots);
        std::memset(host.data(), 0, host.size() * sizeof(KvPageQ8SoA));
        std::vector<float> kcur(8 * 128), vcur(8 * 128);
        std::vector<KvPageQ8SoA*> ptrs(is_swa ? 16 : 2);
        KvPageQ8SoA* d_pages = dalloc<KvPageQ8SoA>(n_slots);
        for (int i = 0; i < n_slots; ++i) ptrs[i] = d_pages + i;
        auto* d_ptrs = dalloc<KvPageQ8SoA*>(n_slots);
        ck(cudaMemcpy(d_ptrs, ptrs.data(), n_slots * sizeof(void*), cudaMemcpyHostToDevice), "wptrs");
        float* d_k = dalloc<float>(8 * 128), * d_v = dalloc<float>(8 * 128);
        int bad = 0;
        for (int pos = 0; pos < n_pos; ++pos) {
            for (auto& v : kcur) v = (pos % 9 == 0) ? nd(rng) * 1e-3f : nd(rng) * 3.f;   // incl. tiny groups
            for (auto& v : vcur) v = nd(rng) * 3.f;
            ck(cudaMemcpy(d_k, kcur.data(), kcur.size() * 4, cudaMemcpyHostToDevice), "kcur");
            ck(cudaMemcpy(d_v, vcur.data(), vcur.size() * 4, cudaMemcpyHostToDevice), "vcur");
            k::inkling2_kv_write(d_ptrs, d_k, d_v, pos, is_swa != 0, nullptr);
            ck(cudaGetLastError(), "wlaunch");
            // host reference into the mirrored slot
            const int p = is_swa ? ((pos >> 6) & 15) : (pos >> 6), t = pos & 63;
            for (int kv_h = 0; kv_h < 8; ++kv_h)
                for (int side = 0; side < 2; ++side) {
                    const float* cur = side ? &vcur[kv_h * 128] : &kcur[kv_h * 128];
                    for (int b = 0; b < 4; ++b) {
                        int32_t codes[32]; uint16_t sc;
                        quant_q8_0_block(cur + b * 32, 32, codes, &sc);
                        for (int j = 0; j < 32; ++j) {
                            const int dim = b * 32 + j, word = dim >> 2, byte = dim & 3;
                            auto& cell = side ? host[p].v_qs[kv_h][t][word] : host[p].k_qs[kv_h][t][word];
                            if (byte == 0) cell = 0;
                            cell |= (uint32_t)(uint8_t)codes[j] << (8 * byte);
                        }
                        (side ? host[p].v_d[kv_h][t][b] : host[p].k_d[kv_h][t][b]) = sc;
                    }
                }
        }
        ck(cudaDeviceSynchronize(), "wsync");
        std::vector<KvPageQ8SoA> dev(n_slots);
        ck(cudaMemcpy(dev.data(), d_pages, n_slots * sizeof(KvPageQ8SoA), cudaMemcpyDeviceToHost), "wpages");
        if (std::memcmp(dev.data(), host.data(), n_slots * sizeof(KvPageQ8SoA)) != 0) {
            for (size_t i = 0; i < n_slots * sizeof(KvPageQ8SoA) / 4 && !bad; ++i)
                if (memcmp((char*)dev.data() + 4 * i, (char*)host.data() + 4 * i, 4)) ++bad;
            std::printf("  writer swa=%d: MISMATCH (first differing int32 at %d)\n", is_swa, bad);
            ++g_fail;
        } else {
            std::printf("  writer swa=%d: %d pages BITWISE equal (codes + fp16 scales)\n", is_swa, n_slots);
        }
        cudaFree(d_pages); cudaFree(d_ptrs); cudaFree(d_k); cudaFree(d_v);
    }
}

}  // namespace

int main() {
    std::mt19937 rng(1234);
    std::printf("inkling2_attn M2a parity (gfx1030)\n");
    writer_test(rng);
    run_case("full attention perm pages", 5000, false, 4, rng);
    run_case("full attention splits=1", 5000, false, 1, rng);
    run_case("full attention splits=7", 5000, false, 7, rng);
    run_case("zone boundary dist1023/1024", 1088, false, 3, rng);
    run_case("SWA ring wrap (spec case)", 1050, true, 4, rng);
    run_case("SWA splits=1", 1050, true, 1, rng);
    run_case("single token q_pos=0", 0, false, 4, rng);
    run_case("one page q_pos=63", 63, false, 2, rng);
    std::printf(g_fail ? "RESULT: %d FAILURES\n" : "RESULT: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
