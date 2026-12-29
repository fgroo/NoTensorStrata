// ncx_sdot4_host_ref.cpp - host reference of the gguf-sdot4 numerics check (g++). For every section of every superblock
// of every row: dequant_sb_host (the bit-exact engine dequantizer) vs the host mirror of gguf_chunk_to_i8 /
// gguf_section_scale (int8 word x db must be BITWISE the host weight), then the device decoder's words (dev_decode_all)
// must equal the mirror's words and scale words. Rows: synthetic random superblocks for all five codes (every grid index
// pattern, finite d) + real rows extracted from the GSQ-RCO IQ3_XXS GGUF (extract_rows.py: 4 rows of every expert of every
// MoE layer, both matrices, + all rows of 16 experts of layer 3).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#define NCX_GGUF_IQ_HOST_ONLY
#include "nemochonk_gguf_iq.hpp"

using namespace nemochonk::gguf_iq;

extern "C" int dev_decode_all(const uint8_t* h_rows, size_t rows_bytes, const int* rec_off, const int* rec_code,
                              const int* rec_nsb, const int* rec_sbb, const int* sec_off, int nrec, int max_nsb,
                              uint32_t* h_out, unsigned long long* h_mism);

static uint64_t sm64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// ---- host mirror of the device decoder (scalar per-byte sign application; same byte offsets) ----
static uint32_t h_sign4(uint32_t mag, uint32_t sg4) {
    uint32_t r = 0;
    for (int b = 0; b < 4; ++b) {
        const int m = (int)((mag >> (8 * b)) & 0xFFu);
        const int v = ((sg4 >> b) & 1u) ? -m : m;
        r |= (uint32_t)(v & 0xFF) << (8 * b);
    }
    return r;
}
static uint32_t h_ksigns(uint32_t v7) { return v7 | ((uint32_t)(__builtin_popcount(v7) & 1) << 7); }

static void h_chunk(int code, const uint8_t* sb, int ib32, int lc, uint32_t& w0, uint32_t& w1) {
    switch (code) {
        case CODE_IQ3_XXS: {
            const uint32_t aux = ld_u32_le(sb + 66 + 4 * ib32);
            const uint32_t qpair = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const uint32_t sg = ksigns_iq2xs[(aux >> (7 * lc)) & 0x7Fu];
            w0 = h_sign4(iq3xxs_grid[qpair & 0xFFu], sg & 0xFu);
            w1 = h_sign4(iq3xxs_grid[qpair >> 8], sg >> 4);
            break;
        }
        case CODE_IQ3_S: {
            const uint8_t qhb = sb[66 + ib32];
            const uint32_t qpair = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const int i1 = (int)(qpair & 0xFFu) | (((int)qhb << (8 - 2 * lc)) & 0x100);
            const int i2 = (int)(qpair >> 8) | (((int)qhb << (7 - 2 * lc)) & 0x100);
            const uint32_t sg = sb[74 + 4 * ib32 + lc];
            w0 = h_sign4(iq3s_grid[i1], sg & 0xFu);
            w1 = h_sign4(iq3s_grid[i2], sg >> 4);
            break;
        }
        case CODE_IQ2_XXS: {
            const uint32_t aux0 = ld_u32_le(sb + 2 + 8 * ib32);
            const uint32_t aux1 = ld_u32_le(sb + 2 + 8 * ib32 + 4);
            const uint64_t g64 = iq2xxs_grid[(aux0 >> (8 * lc)) & 0xFFu];
            const uint32_t sg = ksigns_iq2xs[(aux1 >> (7 * lc)) & 0x7Fu];
            w0 = h_sign4((uint32_t)g64, sg & 0xFu);
            w1 = h_sign4((uint32_t)(g64 >> 32), sg >> 4);
            break;
        }
        case CODE_IQ2_XS: {
            const uint32_t qv = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const uint64_t g64 = iq2xs_grid[qv & 0x1FFu];
            const uint32_t sg = ksigns_iq2xs[qv >> 9];
            w0 = h_sign4((uint32_t)g64, sg & 0xFu);
            w1 = h_sign4((uint32_t)(g64 >> 32), sg >> 4);
            break;
        }
        case CODE_IQ2_S: {
            const int idx = (int)sb[2 + 4 * ib32 + lc] | (((int)sb[66 + ib32] << (8 - 2 * lc)) & 0x300);
            const uint64_t g64 = iq2s_grid[idx];
            const uint32_t sg = sb[34 + 4 * ib32 + lc];
            w0 = h_sign4((uint32_t)g64, sg & 0xFu);
            w1 = h_sign4((uint32_t)(g64 >> 32), sg >> 4);
            break;
        }
        default: w0 = 0u; w1 = 0u; break;
    }
}
// scale words exactly as the device stores them (float bits of db, or the packed dual word)
static uint32_t h_scale_word(int code, const uint8_t* sb, int ib32, float& db0, float& db1) {
    const float d = fp16_bits_to_f32(ld_u16_le(sb));
    db0 = db1 = 0.f;
    switch (code) {
        case CODE_IQ3_XXS: { const uint32_t aux = ld_u32_le(sb + 66 + 4 * ib32); db0 = db1 = d * (0.5f + (float)(aux >> 28)) * 0.5f; uint32_t u; std::memcpy(&u, &db0, 4); return u; }
        case CODE_IQ3_S:   { const uint8_t scb = sb[106 + (ib32 >> 1)]; db0 = db1 = d * (float)(1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xFu))); uint32_t u; std::memcpy(&u, &db0, 4); return u; }
        case CODE_IQ2_XXS: { const uint32_t aux1 = ld_u32_le(sb + 2 + 8 * ib32 + 4); db0 = db1 = d * (0.5f + (float)(aux1 >> 28)) * 0.25f; uint32_t u; std::memcpy(&u, &db0, 4); return u; }
        case CODE_IQ2_XS:  { const uint8_t scb = sb[66 + ib32]; db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f; db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
                             return (uint32_t)ld_u16_le(sb) | ((uint32_t)(1 + 2 * (scb & 0xFu)) << 16) | ((uint32_t)(1 + 2 * (scb >> 4)) << 24); }
        case CODE_IQ2_S:   { const uint8_t scb = sb[74 + ib32]; db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f; db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
                             return (uint32_t)ld_u16_le(sb) | ((uint32_t)(1 + 2 * (scb & 0xFu)) << 16) | ((uint32_t)(1 + 2 * (scb >> 4)) << 24); }
        default: return 0u;
    }
}

struct Set {
    std::vector<uint8_t> rows;
    std::vector<int> off, code, nsb, sbb, sec;
    int max_nsb = 0;
    void add(int c, const uint8_t* row, int nsbv) {
        const int sbbv = gguf_sb_bytes(c);
        off.push_back((int)rows.size());
        rows.insert(rows.end(), row, row + (size_t)nsbv * sbbv);
        code.push_back(c); nsb.push_back(nsbv); sbb.push_back(sbbv);
        sec.push_back(nsbv * 8);
        max_nsb = std::max(max_nsb, nsbv);
    }
    void finish() { int s = 0; for (auto& v : sec) { const int t = v; v = s; s += t; } sec.push_back(s); }
};

static const char* cname(int c) { return code_name(c); }

static int check(const char* tag, Set& S, const uint32_t* dev_words, bool run_dev) {
    const int n = (int)S.off.size();
    uint64_t n_weights = 0, bit_mis = 0, mirror_mis = 0, scale_mis = 0, dev_mis = 0, packed_mis = 0;
    uint64_t per_code_w[40] = {0}, per_code_mis[40] = {0};
    std::vector<uint32_t> mirror;
    if (run_dev) mirror.resize((size_t)S.sec[n] * 9);
    float y[256];
    for (int r = 0; r < n; ++r) {
        const int c = S.code[r], sbb = S.sbb[r], nsb = S.nsb[r];
        const uint8_t* row = S.rows.data() + S.off[r];
        for (int sbi = 0; sbi < nsb; ++sbi) {
            const uint8_t* sb = row + (size_t)sbi * sbb;
            dequant_sb_host(c, sb, y);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                float db0, db1;
                const uint32_t sw = h_scale_word(c, sb, ib32, db0, db1);
                uint32_t* m = run_dev ? &mirror[((size_t)S.sec[r] + (size_t)sbi * 8 + ib32) * 9] : nullptr;
                if (m) m[8] = sw;
                // the packed word must reproduce the host's two db floats bitwise (d * n / 8)
                if (gguf_dual_scale(c)) {
                    const float d = fp16_bits_to_f32((uint16_t)(sw & 0xFFFFu));
                    const float q0 = (float)(1 + 2 * (sb[c == CODE_IQ2_XS ? 66 + ib32 : 74 + ib32] & 0xFu)) * (d * 0.125f);
                    const float q1 = (float)(1 + 2 * (sb[c == CODE_IQ2_XS ? 66 + ib32 : 74 + ib32] >> 4)) * (d * 0.125f);
                    if (std::memcmp(&q0, &db0, 4) != 0 || std::memcmp(&q1, &db1, 4) != 0) ++packed_mis;
                } else {
                    // the stored word must be the bits of the host formula's db (exact fp32)
                    const float d = fp16_bits_to_f32(ld_u16_le(sb));
                    float ref = 0.f;
                    if (c == CODE_IQ3_XXS) ref = d * (0.5f + (float)(ld_u32_le(sb + 66 + 4 * ib32) >> 28)) * 0.5f;
                    else if (c == CODE_IQ3_S) { const uint8_t scb = sb[106 + (ib32 >> 1)]; ref = d * (float)(1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0xFu))); }
                    else if (c == CODE_IQ2_XXS) ref = d * (0.5f + (float)(ld_u32_le(sb + 2 + 8 * ib32 + 4) >> 28)) * 0.25f;
                    if (std::memcmp(&sw, &ref, 4) != 0) ++scale_mis;
                }
                for (int lc = 0; lc < 4; ++lc) {
                    uint32_t w0, w1;
                    h_chunk(c, sb, ib32, lc, w0, w1);
                    if (m) { m[2 * lc + 0] = w0; m[2 * lc + 1] = w1; }
                    const float dbl = (lc < 2) ? db0 : db1;
                    const uint32_t ws[2] = {w0, w1};
                    for (int h = 0; h < 2; ++h)
                        for (int b = 0; b < 4; ++b) {
                            const int8_t w = (int8_t)((ws[h] >> (8 * b)) & 0xFFu);
                            const float wf = (float)w * dbl;
                            const float yh = y[32 * ib32 + 8 * lc + 4 * h + b];
                            ++n_weights; ++per_code_w[c];
                            if (std::memcmp(&wf, &yh, 4) != 0) { ++bit_mis; ++per_code_mis[c]; }
                        }
                }
            }
        }
    }
    if (run_dev) {
        const size_t nw = (size_t)S.sec[n] * 9;
        for (size_t i = 0; i < nw; ++i) if (mirror[i] != dev_words[i]) ++dev_mis;
        // the per-weight count of the device words vs the host dequant (the decisive number)
        uint64_t dev_bit_mis = 0;
        for (int r = 0; r < n; ++r) {
            const int c = S.code[r], sbb = S.sbb[r], nsb = S.nsb[r];
            const uint8_t* row = S.rows.data() + S.off[r];
            for (int sbi = 0; sbi < nsb; ++sbi) {
                const uint8_t* sb = row + (size_t)sbi * sbb;
                dequant_sb_host(c, sb, y);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint32_t* dw = dev_words + ((size_t)S.sec[r] + (size_t)sbi * 8 + ib32) * 9;
                    float db0, db1;
                    h_scale_word(c, sb, ib32, db0, db1);
                    if (gguf_dual_scale(c)) {
                        const float d = fp16_bits_to_f32((uint16_t)(dw[8] & 0xFFFFu));
                        db0 = (float)(int)((dw[8] >> 16) & 0xFFu) * (d * 0.125f);
                        db1 = (float)(int)(dw[8] >> 24) * (d * 0.125f);
                    } else db0 = db1 = *(const float*)&dw[8];
                    for (int lc = 0; lc < 4; ++lc) {
                        const float dbl = (lc < 2) ? db0 : db1;
                        for (int h = 0; h < 2; ++h)
                            for (int b = 0; b < 4; ++b) {
                                const int8_t w = (int8_t)((dw[2 * lc + h] >> (8 * b)) & 0xFFu);
                                const float wf = (float)w * dbl;
                                if (std::memcmp(&wf, &y[32 * ib32 + 8 * lc + 4 * h + b], 4) != 0) ++dev_bit_mis;
                            }
                    }
                }
            }
        }
        std::printf("%s: DEVICE decoder vs dequant_sb_host: %llu mismatches of %llu weights (word diffs vs mirror %llu)\n",
                    tag, (unsigned long long)dev_bit_mis, (unsigned long long)n_weights, (unsigned long long)dev_mis);
        mirror_mis = dev_bit_mis;
    }
    std::printf("%s: host mirror vs dequant_sb_host: %llu mismatches of %llu weights; scale-word mismatches %llu, packed-dual %llu\n",
                tag, (unsigned long long)bit_mis, (unsigned long long)n_weights, (unsigned long long)scale_mis, (unsigned long long)packed_mis);
    for (int c = CODE_Q8_0; c <= CODE_IQ1_M; ++c)
        if (per_code_w[c]) std::printf("    %-8s %12llu weights, %llu mismatches\n", cname(c), (unsigned long long)per_code_w[c], (unsigned long long)per_code_mis[c]);
    return (int)((bit_mis | mirror_mis | scale_mis | packed_mis) != 0);
}

int main(int argc, char** argv) {
    const char* real = argc > 1 ? argv[1] : nullptr;
    bool run_dev = argc > 2 && std::strcmp(argv[2], "dev") == 0;
    // ---- synthetic: random superblocks, finite d, 5 codes ----
    Set S;
    {
        const int codes[] = {CODE_IQ3_XXS, CODE_IQ3_S, CODE_IQ2_XXS, CODE_IQ2_XS, CODE_IQ2_S};
        uint64_t seed = 0x5EEDC0DE1234ull;
        std::vector<uint8_t> row(16 * 110);
        for (int c : codes)
            for (int r = 0; r < 4096; ++r) {
                const int sbb = gguf_sb_bytes(c);
                for (int i = 0; i < 16 * sbb; ++i) row[i] = (uint8_t)sm64(seed);
                for (int s = 0; s < 16; ++s) {  // finite fp16 d in [0.5, 0.6) and also subnormal / tiny / large cases
                    uint16_t dh;
                    if (r % 16 == 1) dh = (uint16_t)(0x0000 + (sm64(seed) & 0x3u));          // subnormal
                    else if (r % 16 == 2) dh = (uint16_t)(0x7B00 + (sm64(seed) & 0xFFu));     // large (2^15..)
                    else if (r % 16 == 3) dh = 0x0000;                                        // zero d
                    else dh = (uint16_t)(0x3800 + (sm64(seed) & 0xFu));
                    row[(size_t)s * sbb + 0] = (uint8_t)(dh & 0xFF);
                    row[(size_t)s * sbb + 1] = (uint8_t)(dh >> 8);
                }
                S.add(c, row.data(), 16);
            }
        S.finish();
    }
    int rc = check("SYNTHETIC", S, nullptr, false);
    std::vector<uint32_t> dev_words;
    if (run_dev) {
        unsigned long long mism[2] = {0, 0};
        dev_words.resize((size_t)S.sec.back() * 9);
        if (dev_decode_all(S.rows.data(), S.rows.size(), S.off.data(), S.code.data(), S.nsb.data(), S.sbb.data(), S.sec.data(),
                           (int)S.off.size(), S.max_nsb, dev_words.data(), mism) != 0) return 2;
        std::printf("SYNTHETIC: device vs gguf-expdec dp4a-form words: %llu word mismatches, %llu integer-dot mismatches (random int8 x)\n",
                    mism[0], mism[1]);
        rc |= check("SYNTHETIC", S, dev_words.data(), true);
        rc |= (mism[0] | mism[1]) != 0;
    }
    if (real) {
        Set R;
        FILE* f = std::fopen(real, "rb");
        if (!f) { std::perror("open"); return 3; }
        uint32_t magic = 0;
        if (std::fread(&magic, 4, 1, f) != 1 || magic != 0x5D0C0DE) { std::fprintf(stderr, "bad real_rows magic\n"); return 3; }
        std::vector<uint8_t> row(16 * 272);
        for (;;) {
            uint32_t h[4];
            if (std::fread(h, 4, 4, f) != 4) break;
            const int c = (int)h[0], sbb = (int)h[1], nsb = (int)h[2], nr = (int)h[3];
            if (std::fread(row.data(), 1, (size_t)nr * nsb * sbb, f) != (size_t)nr * nsb * sbb) { std::fprintf(stderr, "truncated\n"); return 3; }
            for (int r = 0; r < nr; ++r) R.add(c, row.data() + (size_t)r * nsb * sbb, nsb);
        }
        std::fclose(f);
        R.finish();
        std::printf("REAL: %zu rows, %d sections\n", R.off.size(), R.sec.back());
        rc |= check("REAL", R, nullptr, false);
        if (run_dev) {
            unsigned long long mism[2] = {0, 0};
            dev_words.assign((size_t)R.sec.back() * 9, 0);
            if (dev_decode_all(R.rows.data(), R.rows.size(), R.off.data(), R.code.data(), R.nsb.data(), R.sbb.data(), R.sec.data(),
                               (int)R.off.size(), R.max_nsb, dev_words.data(), mism) != 0) return 2;
            std::printf("REAL: device vs gguf-expdec dp4a-form words: %llu word mismatches, %llu integer-dot mismatches (random int8 x)\n",
                        mism[0], mism[1]);
            rc |= check("REAL", R, dev_words.data(), true);
            rc |= (mism[0] | mism[1]) != 0;
        }
    }
    std::printf("GGUF-SDOT4-NUMERICS: verdict=%s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
