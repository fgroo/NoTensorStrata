// ncx_golden_check.cpp - host cross-check of the requant probe's codec decode formulas
// against the Ultra pack's Section 5 golden vectors (S3_K / MXFP4 / E8P / S8_K):
// decode(enc) with the probe's formulas; compare vs the f16 reference row and dot_f32.
#include "nemochonk_pack.hpp"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>

static inline float half_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0) { if (!m) bits = s; else { int sh = 0; while (!(m & 0x400u)) { m <<= 1; ++sh; } m &= 0x3FFu; bits = s | ((uint32_t)(113 - sh) << 23) | (m << 13); } }
    else if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else bits = s | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static const float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// per-256-superblock codecs, EXACTLY the formulas used in ncx_requant_probe.cpp
static void dec_sb_s3(const uint8_t* sb, float* y) {
    const float d = half_f32((uint16_t)(sb[0] | (sb[1] << 8)));
    float eff[4];
    for (int g = 0; g < 4; ++g) eff[g] = d * (float)sb[2 + g] * (1.0f / 255.0f);
    for (int t = 0; t < 256; ++t) {
        const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
        y[t] = eff[t >> 6] * ((float)q - 3.5f);
    }
}
static void dec_sb_e8p(const uint8_t* sb, const float* e8p_tab, float* y) {
    const float d = half_f32((uint16_t)(sb[0] | (sb[1] << 8)));
    float eff[4];
    for (int g = 0; g < 4; ++g) eff[g] = d * (float)sb[2 + g] * (1.0f / 255.0f);
    for (int l8 = 0; l8 < 32; ++l8) {
        uint16_t v;
        std::memcpy(&v, sb + 6 + 2 * l8, 2);
        const float e = eff[l8 >> 1];
        for (int k = 0; k < 8; ++k)
            y[l8 * 8 + k] = ((v >> (8 + k)) & 1) ? -e * e8p_tab[(v & 255) * 8 + k] : e * e8p_tab[(v & 255) * 8 + k];
    }
}
static void dec_sb_s8(const uint8_t* sb, float* y) {
    const float d = half_f32((uint16_t)(sb[0] | (sb[1] << 8)));
    float eff[4];
    for (int g = 0; g < 4; ++g) eff[g] = d * (float)sb[2 + g] * (1.0f / 255.0f);
    for (int t = 0; t < 256; ++t) y[t] = eff[t >> 6] * (float)(int8_t)sb[6 + t];
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s Ultra.strata\n", argv[0]); return 2; }
    nemochonk::Pack p;
    std::string err;
    if (!p.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    std::vector<float> e8p_tab(256 * 8, 0.f);
    {
        std::vector<uint8_t> raw(2048);
        if (p.pread_all(raw.data(), p.sec_off[1], 2048) || p.have_e8p) {
            if (p.have_e8p) for (size_t i = 0; i < 2048; ++i) e8p_tab[i] = (float)p.e8p[i];
        }
    }
    if (p.s5.empty()) { std::printf("no s5 records\n"); return 1; }
    const float* x = (const float*)(p.s5_blob + p.s5_x_off);
    int npass = 0, nfail = 0;
    for (auto& r : p.s5) {
        const int n = r.n_elems;
        const bool is_mx = r.code == "MXFP4", is_s3 = r.code == "S3_K", is_e8 = r.code == "E8P", is_s8 = r.code == "S8_K";
        if (!is_mx && !is_s3 && !is_e8 && !is_s8) continue;
        std::vector<uint8_t> enc(r.enc_bytes);
        p.pread_all(enc.data(), (uint64_t)((const uint8_t*)p.s5_blob - p.map) + r.enc_off, r.enc_bytes);
        std::vector<float> y((size_t)n);
        if (is_mx) {
            const uint8_t* nib = enc.data();
            const uint8_t* sc = enc.data() + n / 2;
            for (int t = 0; t < n; ++t) {
                const uint8_t byte = nib[t >> 1];
                const int v = (t & 1) ? (byte >> 4) : (byte & 15);
                const int e = sc[t >> 5];
                y[(size_t)t] = (e == 255) ? 0.f : kE2M1[v & 7] * std::ldexp(1.0f, e - 127) * ((v & 8) ? -1.f : 1.f);
            }
        } else {
            const int sbb = is_s3 ? 102 : is_e8 ? 70 : 262;
            const int nsb = n / 256;
            for (int s = 0; s < nsb; ++s) {
                float* ysb = y.data() + (size_t)s * 256;
                const uint8_t* sb = enc.data() + (size_t)s * sbb;
                if (is_s3) dec_sb_s3(sb, ysb);
                else if (is_e8) dec_sb_e8p(sb, e8p_tab.data(), ysb);
                else dec_sb_s8(sb, ysb);
            }
        }
        double dot = 0;
        for (int i = 0; i < n; ++i) dot += (double)y[(size_t)i] * (double)x[i];
        double maxd = 0, maxref = 0;
        {
            const uint16_t* ref16 = (const uint16_t*)(p.s5_blob + r.dec_off);
            for (int i = 0; i < n; ++i) {
                const float rf = half_f32(ref16[i]);
                maxd = std::max(maxd, (double)std::fabs(rf - y[(size_t)i]));
                maxref = std::max(maxref, (double)std::fabs(rf));
            }
        }
        const double ref = r.dot_f32;
        const double denom = std::fabs(ref) > 1e-9 ? std::fabs(ref) : 1.0;
        const double rel = std::fabs(dot - ref) / denom;
        const bool ok = rel < 2e-3 && maxd <= 2e-3 * std::max(1.0, maxref);
        (ok ? npass : nfail)++;
        std::printf("%-6s code=%2d n=%5d max|dec-f16ref|=%.3e dot=%12.5f want=%12.5f rel=%.2e %s\n", r.code.c_str(), r.code_id, n, maxd,
                    dot, ref, rel, ok ? "PASS" : "FAIL");
    }
    std::printf("golden host cross-check: %d pass, %d fail\n", npass, nfail);
    return nfail ? 1 : 0;
}
