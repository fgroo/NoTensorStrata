// tests/quant/quant_selftest.cpp - the layer without ggml: type table, probe, and every kernel against the reference (selfcheck.hpp).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/strata-quant-common.h"
#include "strata/quant/types.hpp"

namespace sq = strata::quant;

static int g_fail = 0;
#define CHECK(c, ...)                                  \
    do {                                               \
        if (!(c)) {                                    \
            ++g_fail;                                  \
            std::printf("FAIL line %d: ", __LINE__);   \
            std::printf(__VA_ARGS__);                  \
            std::printf("\n");                         \
        }                                              \
    } while (0)

namespace {

constexpr uint16_t kH1 = 0x3C00, kH05 = 0x3800, kH025 = 0x3400, kH2 = 0x4000;

struct TestRng {
    uint64_t s;
    explicit TestRng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
};

template <typename B>
B* tblk(std::vector<uint8_t>& row, size_t i) {
    return reinterpret_cast<B*>(row.data()) + i;
}

std::vector<uint8_t> make_test_weights(sq::Type t, int n, TestRng& r) {
    const sq::TypeInfo* ti = sq::type_info(t);
    const size_t nb = (size_t) (n / ti->blck);
    std::vector<uint8_t> row(nb * ti->bytes);
    for (uint8_t& b : row) b = (uint8_t) r.next();
    for (size_t i = 0; i < nb; ++i) {
        switch (t) {
            case sq::Type::Q2_0: tblk<block_q2_0>(row, i)->d = kH1; break;
            case sq::Type::Q4_0: tblk<block_q4_0>(row, i)->d = kH1; break;
            case sq::Type::Q4_1: tblk<block_q4_1>(row, i)->data.data.d = kH1; tblk<block_q4_1>(row, i)->data.data.m = kH05; break;
            case sq::Type::Q5_0: tblk<block_q5_0>(row, i)->d = kH1; break;
            case sq::Type::Q5_1: tblk<block_q5_1>(row, i)->data.data.d = kH1; tblk<block_q5_1>(row, i)->data.data.m = kH05; break;
            case sq::Type::Q8_0: tblk<block_q8_0>(row, i)->d = kH05; break;
            case sq::Type::IQ4_NL: tblk<block_iq4_nl>(row, i)->d = kH1; break;
            case sq::Type::MXFP4: tblk<block_mxfp4>(row, i)->e = 127; break;
            case sq::Type::NVFP4: for (int j = 0; j < 4; ++j) tblk<block_nvfp4>(row, i)->d[j] = 0x38; break;
            case sq::Type::Q2_K: tblk<block_q2_K>(row, i)->data.data.d = kH1; tblk<block_q2_K>(row, i)->data.data.dmin = kH05; break;
            case sq::Type::Q3_K: tblk<block_q3_K>(row, i)->d = kH1; break;
            case sq::Type::Q4_K: tblk<block_q4_K>(row, i)->data.data.d = kH1; tblk<block_q4_K>(row, i)->data.data.dmin = kH05; break;
            case sq::Type::Q5_K: tblk<block_q5_K>(row, i)->data.data.d = kH1; tblk<block_q5_K>(row, i)->data.data.dmin = kH05; break;
            case sq::Type::Q6_K: tblk<block_q6_K>(row, i)->d = kH1; break;
            case sq::Type::IQ2_XXS: tblk<block_iq2_xxs>(row, i)->d = kH1; break;
            case sq::Type::IQ2_XS: tblk<block_iq2_xs>(row, i)->d = kH1; break;
            case sq::Type::IQ2_S: tblk<block_iq2_s>(row, i)->d = kH1; break;
            case sq::Type::IQ3_XXS: tblk<block_iq3_xxs>(row, i)->d = kH1; break;
            case sq::Type::IQ3_S: tblk<block_iq3_s>(row, i)->d = kH1; break;
            case sq::Type::IQ1_S: tblk<block_iq1_s>(row, i)->d = kH1; break;
            case sq::Type::IQ4_XS: tblk<block_iq4_xs>(row, i)->d = kH1; break;
            case sq::Type::IQ1_M: {
                uint16_t* sc = reinterpret_cast<uint16_t*>(tblk<block_iq1_m>(row, i)->scales);
                sc[0] = (uint16_t) (sc[0] & 0x0FFF);
                sc[1] = (uint16_t) (sc[1] & 0x0FFF);
                sc[2] = (uint16_t) ((sc[2] & 0x0FFF) | 0xC000);
                sc[3] = (uint16_t) ((sc[3] & 0x0FFF) | 0x3000);
                break;
            }
            default: break;
        }
    }
    return row;
}

std::vector<uint8_t> make_test_act(sq::Type act, int n, TestRng& r, std::vector<float>& af_out) {
    const sq::TypeInfo* ti = sq::type_info(act);
    const size_t nb = (size_t) (n / ti->blck);
    std::vector<uint8_t> row(nb * ti->bytes);
    af_out.resize((size_t) n);
    auto q = [&r] { return (int8_t) ((int) (r.next() % 7) - 3); };
    for (size_t i = 0; i < nb; ++i) {
        if (act == sq::Type::Q8_0) {
            block_q8_0* b = tblk<block_q8_0>(row, i);
            b->d = kH1;
            for (int j = 0; j < QK8_0; ++j) {
                b->qs[j] = q();
                af_out[i * QK8_0 + j] = (float) b->qs[j];
            }
        } else if (act == sq::Type::Q8_1) {
            block_q8_1* b = tblk<block_q8_1>(row, i);
            int sum = 0;
            for (int j = 0; j < QK8_1; ++j) {
                b->qs[j] = q();
                sum += b->qs[j];
                af_out[i * QK8_1 + j] = (float) b->qs[j];
            }
            b->data.data.d = kH1;
            b->data.data.s = sq::fp32_to_fp16((float) sum);
        } else {
            block_q8_K* b = tblk<block_q8_K>(row, i);
            b->d = 1.0f;
            for (int j = 0; j < QK_K; ++j) {
                b->qs[j] = q();
                af_out[i * QK_K + j] = (float) b->qs[j];
            }
            for (int g = 0; g < QK_K / 16; ++g) {
                int sum = 0;
                for (int j = 0; j < 16; ++j) sum += b->qs[g * 16 + j];
                b->bsums[g] = (int16_t) sum;
            }
        }
    }
    return row;
}

void check_dequant_guards() {
    for (sq::Type t : {sq::Type::Q2_0, sq::Type::Q4_0, sq::Type::Q4_1, sq::Type::Q5_0, sq::Type::Q5_1,
                       sq::Type::Q8_0, sq::Type::MXFP4, sq::Type::NVFP4, sq::Type::Q2_K, sq::Type::Q3_K,
                       sq::Type::Q4_K, sq::Type::Q5_K, sq::Type::Q6_K, sq::Type::IQ1_S, sq::Type::IQ1_M,
                       sq::Type::IQ2_XXS, sq::Type::IQ2_XS, sq::Type::IQ2_S, sq::Type::IQ3_XXS,
                       sq::Type::IQ3_S, sq::Type::IQ4_NL, sq::Type::IQ4_XS}) {
        CHECK(sq::can_dequant(t), "expected can_dequant true for type %d", (int) t);
    }
    for (sq::Type t : {sq::Type::F32, sq::Type::F16, sq::Type::BF16, sq::Type::Q8_1, sq::Type::Q8_K, (sq::Type) 999}) {
        CHECK(!sq::can_dequant(t), "expected can_dequant false for type %d", (int) t);
    }

    float canary[64];
    for (float& v : canary) v = -77.5f;
    block_iq4_nl nl{};
    nl.d = kH1;
    CHECK(!sq::dequant_row(sq::Type::Q8_K, &nl, canary, 256), "dequant_row must refuse Q8_K");
    CHECK(!sq::dequant_row((sq::Type) 999, &nl, canary, 32), "dequant_row must refuse unknown type");
    CHECK(!sq::dequant_row(sq::Type::IQ4_NL, &nl, canary, 17), "dequant_row must refuse unaligned IQ4_NL");
    CHECK(!sq::dequant_row(sq::Type::Q4_K, &nl, canary, 128), "dequant_row must refuse partial Q4_K block");
    CHECK(!sq::dequant_row(sq::Type::IQ4_NL, &nl, canary, -32), "dequant_row must refuse negative n");
    CHECK(!sq::dequant_row(sq::Type::IQ4_NL, nullptr, canary, 32), "dequant_row must refuse nullptr src");
    CHECK(!sq::dequant_row(sq::Type::IQ4_NL, &nl, nullptr, 32), "dequant_row must refuse nullptr dst");
    CHECK(sq::dequant_row(sq::Type::IQ4_NL, nullptr, nullptr, 0), "dequant_row(n=0) must succeed");
    CHECK(canary[0] == -77.5f && canary[63] == -77.5f, "refused dequant_row mutated canary buffer");
}

void check_iq4_dequant() {
    // IQ4_NL: two blocks with distinct scales (1.0 and 0.5) covering all 16 kvalues_iq4nl entries in both halves
    block_iq4_nl b[2]{};
    b[0].d = kH1;
    b[1].d = kH05;
    for (int j = 0; j < QK4_NL / 2; ++j) {
        b[0].qs[j] = (uint8_t) (j | (((15 - j) & 0xF) << 4));
        b[1].qs[j] = (uint8_t) (((j + 3) & 0xF) | (((j + 7) & 0xF) << 4));
    }
    float out[2 * QK4_NL]{};
    CHECK(sq::dequant_row(sq::Type::IQ4_NL, b, out, 2 * QK4_NL), "dequant_row IQ4_NL failed");
    for (int j = 0; j < QK4_NL / 2; ++j) {
        CHECK(out[j] == (float) kvalues_iq4nl[j], "IQ4_NL b0 lo[%d] got %g want %d", j, out[j], kvalues_iq4nl[j]);
        CHECK(out[j + 16] == (float) kvalues_iq4nl[15 - j], "IQ4_NL b0 hi[%d] got %g want %d", j, out[j + 16], kvalues_iq4nl[15 - j]);
        CHECK(out[QK4_NL + j] == 0.5f * kvalues_iq4nl[(j + 3) & 0xF], "IQ4_NL b1 lo[%d]", j);
        CHECK(out[QK4_NL + j + 16] == 0.5f * kvalues_iq4nl[(j + 7) & 0xF], "IQ4_NL b1 hi[%d]", j);
    }

    // IQ4_XS: 8 subblocks of 32 with 6-bit packed scales (testing zero, negative, and positive scales across scales_l + scales_h)
    block_iq4_xs xs{};
    xs.d = kH05;
    // Subblock ls values: {34 (+2), 31 (-1), 32 (0), 48 (+16), 16 (-16), 33 (+1), 30 (-2), 35 (+3)}
    const int ls_want[8] = {34, 31, 32, 48, 16, 33, 30, 35};
    xs.scales_h = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const int lo4 = ls_want[ib] & 0xF;
        const int hi2 = (ls_want[ib] >> 4) & 0x3;
        if (ib % 2 == 0) xs.scales_l[ib / 2] = (uint8_t) lo4;
        else xs.scales_l[ib / 2] |= (uint8_t) (lo4 << 4);
        xs.scales_h |= (uint16_t) (hi2 << (2 * ib));
    }
    for (int j = 0; j < QK_K / 2; ++j) xs.qs[j] = (uint8_t) ((j & 0xF) | (((j * 3 + 1) & 0xF) << 4));
    float xs_out[QK_K]{};
    CHECK(sq::dequant_row(sq::Type::IQ4_XS, &xs, xs_out, QK_K), "dequant_row IQ4_XS failed");
    for (int ib = 0; ib < 8; ++ib) {
        const float dl = 0.5f * (float) (ls_want[ib] - 32);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = xs.qs[ib * 16 + j];
            CHECK(xs_out[ib * 32 + j] == dl * kvalues_iq4nl[q & 0xF], "IQ4_XS ib=%d lo=%d", ib, j);
            CHECK(xs_out[ib * 32 + j + 16] == dl * kvalues_iq4nl[q >> 4], "IQ4_XS ib=%d hi=%d", ib, j);
        }
    }
}

void check_kquant_dequants() {
    float out[QK_K]{};

    // Q2_K: distinct 4-bit scale/min pairs in all 16 subblocks across shifts 0, 2, 4, 6 and both halves
    block_q2_K q2{};
    q2.data.data.d = kH05;
    q2.data.data.dmin = kH025;
    for (int is = 0; is < 16; ++is) q2.scales[is] = (uint8_t) (((is & 7) + 1) | (((is % 4) + 2) << 4));
    for (int i = 0; i < QK_K / 4; ++i) q2.qs[i] = (uint8_t) ((i * 53 + 17) & 0xFF);
    CHECK(sq::dequant_row(sq::Type::Q2_K, &q2, out, QK_K), "dequant_row Q2_K failed");
    for (int half = 0; half < 2; ++half) {
        for (int g = 0; g < 4; ++g) {
            const int shift = 2 * g;
            for (int side = 0; side < 2; ++side) {
                const int is = half * 8 + g * 2 + side;
                const float dl = 0.5f * (float) (q2.scales[is] & 0xF);
                const float ml = 0.25f * (float) (q2.scales[is] >> 4);
                for (int l = 0; l < 16; ++l) {
                    const uint8_t qb = q2.qs[half * 32 + side * 16 + l];
                    const float want = dl * (float) ((qb >> shift) & 3) - ml;
                    const int idx = half * 128 + g * 32 + side * 16 + l;
                    CHECK(out[idx] == want, "Q2_K idx=%d got %g want %g", idx, out[idx], want);
                }
            }
        }
    }

    // Q3_K: 6-bit packed scales (with top 2 bits in scales[8..11]) and hmask clearing high bit (0 vs -4)
    block_q3_K q3{};
    q3.d = kH05;
    const uint8_t q3_sc[16] = {33, 30, 32, 40, 24, 35, 29, 31, 45, 19, 32, 36, 28, 34, 31, 63};
    std::memset(q3.scales, 0, sizeof q3.scales);
    for (int i = 0; i < 8; ++i) q3.scales[i] = (uint8_t) ((q3_sc[i] & 0xF) | ((q3_sc[i + 8] & 0xF) << 4));
    for (int i = 0; i < 4; ++i) {
        q3.scales[8 + i] = (uint8_t) ((((q3_sc[i] >> 4) & 3) << 0) | (((q3_sc[i + 4] >> 4) & 3) << 2) |
                                      (((q3_sc[i + 8] >> 4) & 3) << 4) | (((q3_sc[i + 12] >> 4) & 3) << 6));
    }
    for (int i = 0; i < 32; ++i) q3.hmask[i] = (uint8_t) (0x55 ^ (i * 7));
    for (int i = 0; i < 64; ++i) q3.qs[i] = (uint8_t) ((i * 29 + 5) & 0xFF);
    CHECK(sq::dequant_row(sq::Type::Q3_K, &q3, out, QK_K), "dequant_row Q3_K failed");
    for (int half = 0; half < 2; ++half) {
        for (int g = 0; g < 4; ++g) {
            const uint8_t mbit = (uint8_t) (1u << (half * 4 + g));
            const int shift = 2 * g;
            for (int side = 0; side < 2; ++side) {
                const int is = half * 8 + g * 2 + side;
                const float dl = 0.5f * (float) ((int) q3_sc[is] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int qidx = side * 16 + l;
                    const int qv = ((q3.qs[half * 32 + qidx] >> shift) & 3) - ((q3.hmask[qidx] & mbit) ? 0 : 4);
                    const int idx = half * 128 + g * 32 + side * 16 + l;
                    CHECK(out[idx] == dl * (float) qv, "Q3_K idx=%d got %g want %g", idx, out[idx], dl * (float) qv);
                }
            }
        }
    }

    // Q4_K: 6-bit scale/min packing for both j<4 and j>=4, low and high nibbles
    block_q4_K q4{};
    q4.data.data.d = kH05;
    q4.data.data.dmin = kH025;
    const uint8_t k4_d[8] = {3, 17, 63, 41, 19, 35, 52, 61};
    const uint8_t k4_m[8] = {1, 8, 22, 45, 18, 37, 50, 12};
    for (int j = 0; j < 4; ++j) {
        q4.scales[j] = (uint8_t) ((k4_d[j] & 63) | (((k4_d[j + 4] >> 4) & 3) << 6));
        q4.scales[j + 4] = (uint8_t) ((k4_m[j] & 63) | (((k4_m[j + 4] >> 4) & 3) << 6));
        q4.scales[j + 8] = (uint8_t) ((k4_d[j + 4] & 0xF) | ((k4_m[j + 4] & 0xF) << 4));
    }
    for (int i = 0; i < QK_K / 2; ++i) q4.qs[i] = (uint8_t) ((i * 19 + 3) & 0xFF);
    CHECK(sq::dequant_row(sq::Type::Q4_K, &q4, out, QK_K), "dequant_row Q4_K failed");
    for (int g = 0; g < 4; ++g) {
        const float d1 = 0.5f * k4_d[g * 2], m1 = 0.25f * k4_m[g * 2];
        const float d2 = 0.5f * k4_d[g * 2 + 1], m2 = 0.25f * k4_m[g * 2 + 1];
        for (int l = 0; l < 32; ++l) {
            const uint8_t qb = q4.qs[g * 32 + l];
            CHECK(out[g * 64 + l] == d1 * (qb & 0xF) - m1, "Q4_K lo g=%d l=%d", g, l);
            CHECK(out[g * 64 + 32 + l] == d2 * (qb >> 4) - m2, "Q4_K hi g=%d l=%d", g, l);
        }
    }

    // Q5_K: reuses the exact same scale/min table layout + qh 5th bit
    block_q5_K q5{};
    q5.data.data.d = kH05;
    q5.data.data.dmin = kH025;
    std::memcpy(q5.scales, q4.scales, sizeof q5.scales);
    for (int i = 0; i < 32; ++i) q5.qh[i] = (uint8_t) ((i * 37 + 0xA5) & 0xFF);
    for (int i = 0; i < QK_K / 2; ++i) q5.qs[i] = (uint8_t) ((i * 13 + 7) & 0xFF);
    CHECK(sq::dequant_row(sq::Type::Q5_K, &q5, out, QK_K), "dequant_row Q5_K failed");
    for (int g = 0; g < 4; ++g) {
        const float d1 = 0.5f * k4_d[g * 2], m1 = 0.25f * k4_m[g * 2];
        const float d2 = 0.5f * k4_d[g * 2 + 1], m2 = 0.25f * k4_m[g * 2 + 1];
        const uint8_t u1 = (uint8_t) (1u << (g * 2));
        const uint8_t u2 = (uint8_t) (2u << (g * 2));
        for (int l = 0; l < 32; ++l) {
            const uint8_t qb = q5.qs[g * 32 + l];
            const float w1 = d1 * ((qb & 0xF) + ((q5.qh[l] & u1) ? 16 : 0)) - m1;
            const float w2 = d2 * ((qb >> 4) + ((q5.qh[l] & u2) ? 16 : 0)) - m2;
            CHECK(out[g * 64 + l] == w1, "Q5_K lo g=%d l=%d", g, l);
            CHECK(out[g * 64 + 32 + l] == w2, "Q5_K hi g=%d l=%d", g, l);
        }
    }

    // Q6_K: signed int8 scales across 16 groups of 16, 6-bit 4-quadrant reconstruction (-32)
    block_q6_K q6{};
    q6.d = kH05;
    for (int i = 0; i < 16; ++i) q6.scales[i] = (int8_t) ((i % 2 == 0) ? (i + 1) : -(i + 2));
    for (int i = 0; i < QK_K / 2; ++i) q6.ql[i] = (uint8_t) ((i * 41 + 9) & 0xFF);
    for (int i = 0; i < QK_K / 4; ++i) q6.qh[i] = (uint8_t) ((i * 23 + 3) & 0xFF);
    CHECK(sq::dequant_row(sq::Type::Q6_K, &q6, out, QK_K), "dequant_row Q6_K failed");
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = q6.ql + half * 64;
        const uint8_t* qh = q6.qh + half * 32;
        const int8_t* sc = q6.scales + half * 8;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2v = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3v = (int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4v = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            CHECK(out[half * 128 + l + 0] == 0.5f * sc[is + 0] * q1, "Q6_K q1");
            CHECK(out[half * 128 + l + 32] == 0.5f * sc[is + 2] * q2v, "Q6_K q2");
            CHECK(out[half * 128 + l + 64] == 0.5f * sc[is + 4] * q3v, "Q6_K q3");
            CHECK(out[half * 128 + l + 96] == 0.5f * sc[is + 6] * q4v, "Q6_K q4");
        }
    }
}

int check_dequant_vs_dot_ref() {
    int checked = 0;
    for (int ti_id = 0; ti_id < 150; ++ti_id) {
        const sq::TypeInfo* ti = sq::type_info(ti_id);
        if (ti == nullptr || !ti->has_dot || !sq::can_dequant(ti->type)) continue;
        const sq::TypeInfo* ai = sq::type_info(ti->act);
        const sq::DotKernel* dk = sq::checked_dot_kernel(ti->type, sq::Arith::Generic);
        CHECK(ai != nullptr && dk != nullptr, "missing generic dot kernel for %s", ti->name);
        if (ai == nullptr || dk == nullptr) continue;

        const int unit = ti->blck > ai->blck ? ti->blck : ai->blck;
        TestRng r((uint64_t) ti->type * 997 + 13);
        for (int c : {1, 3}) {
            const int n = unit * c;
            const std::vector<uint8_t> w = make_test_weights(ti->type, n, r);
            std::vector<float> af;
            const std::vector<uint8_t> a = make_test_act(ti->act, n, r, af);
            std::vector<float> wf((size_t) n, 0.0f);
            CHECK(sq::dequant_row(ti->type, w.data(), wf.data(), n), "dequant_row failed for %s", ti->name);
            double dequant_dot = 0.0;
            for (int j = 0; j < n; ++j) dequant_dot += (double) wf[j] * (double) af[j];
            float dot_got = 0.0f;
            dk->fn(n, &dot_got, w.data(), a.data());
            const double diff = std::fabs(dequant_dot - (double) dot_got);
            CHECK(diff <= 1e-4, "%s n=%d: dot(dequant_row) %.9g != dot_ref %.9g (diff=%.3e)",
                  ti->name, n, dequant_dot, (double) dot_got, diff);
        }
        ++checked;
    }
    return checked;
}

}  // namespace

int main() {
    const sq::Caps& c = sq::caps();
    std::printf("quant_selftest: best isa %s, default contract %s (avx=%d avx2=%d avx512=%d vnni=%d neon=%d)\n", sq::isa_name(sq::best_isa()),
                sq::arith_name(sq::default_arith()), c.avx, c.avx2, c.avx512, c.avx512_vnni, c.neon);

    // the table: sizes the GGUF format fixes, unknown ids answered nullptr
    CHECK(sq::row_bytes(12, 256) == 144, "q4_K row of 256 is 144 bytes");
    CHECK(sq::row_bytes(15, 512) == 584, "q8_K row of 512");
    CHECK(sq::row_bytes(8, 64) == 68, "q8_0 row of 64");
    CHECK(sq::row_bytes(42, 128) == 36, "q2_0 row of 128");
    CHECK(sq::row_bytes(12, 100) == 0, "not whole blocks");
    CHECK(sq::type_info(43) == nullptr && sq::type_info(-1) == nullptr && sq::type_info(100) == nullptr && sq::type_info(4) == nullptr, "unknown ids");
    CHECK(sq::type_info(sq::Type::IQ4_NL)->act == sq::Type::Q8_0, "iq4_nl takes q8_0");
    CHECK(sq::type_info(sq::Type::Q5_1)->act == sq::Type::Q8_1, "q5_1 takes q8_1");
    CHECK(sq::type_info(sq::Type::IQ2_S)->act == sq::Type::Q8_K, "iq2_s takes q8_K");

    // every dot kernel the layer has, that this CPU can run, against the Generic reference on exact data
    int dots = 0, acts = 0;
    for (int t = 0; t < 150; ++t) {
        const sq::TypeInfo* ti = sq::type_info(t);
        if (ti == nullptr || !ti->has_dot) continue;
        for (sq::Arith a : {sq::Arith::Generic, sq::Arith::Avx, sq::Arith::Avx2, sq::Arith::Neon}) {
            const sq::DotKernel* ks[16];
            const int n = sq::dot_kernels(ti->type, a, ks, 16);
            for (int i = 0; i < n; ++i) {
                if (!sq::isa_ok(ks[i]->isa)) continue;
                std::string why;
                const bool ok = sq::selfcheck(*ks[i], &why);
                CHECK(ok, "%s", why.c_str());
                ++dots;
            }
        }
        CHECK(sq::dot_kernel(ti->type, sq::Arith::Generic) != nullptr, "%s has no Generic dot", ti->name);
        CHECK(sq::checked_dot_kernel(ti->type, sq::Arith::Generic) != nullptr, "%s has no checked Generic kernel", ti->name);
        CHECK(sq::checked_dot_kernel(ti->type, sq::default_arith()) != nullptr, "%s has no checked kernel of the default contract", ti->name);
    }
    for (sq::Type t : {sq::Type::Q8_0, sq::Type::Q8_1, sq::Type::Q8_K})
        for (sq::Arith a : {sq::Arith::Generic, sq::Arith::Avx, sq::Arith::Avx2, sq::Arith::Neon}) {
            const sq::ActKernel* k = sq::act_kernel(t, a);
            if (k == nullptr || k->arith != a) continue;
            std::string why;
            CHECK(sq::selfcheck(*k, &why), "%s", why.c_str());
            ++acts;
        }
    for (sq::Type t : {sq::Type::Q8_0, sq::Type::Q8_1, sq::Type::Q8_K}) { CHECK(sq::checked_act_kernel(t, sq::Arith::Generic) != nullptr, "no checked Generic activation kernel"); CHECK(sq::checked_act_kernel(t, sq::default_arith()) != nullptr, "no checked activation kernel of the default contract"); }

    check_dequant_guards();
    check_iq4_dequant();
    check_kquant_dequants();
    const int deq_checked = check_dequant_vs_dot_ref();

    // the Q4_0 requantizer: a ramp of 32 values 0..31 -> d = max/-8 with max = 31 -> d = -3.875, ids from the ggml rule
    float ramp[32];
    for (int i = 0; i < 32; ++i) ramp[i] = (float) i;
    unsigned char blk[18];
    sq::quantize_q4_0_ref(ramp, blk, 32);
    CHECK(blk[0] == 0xC0 && blk[1] == 0xC3, "q4_0 scale of the ramp is fp16 -3.875 (0xC3C0), got %02x%02x", blk[1], blk[0]);
    CHECK(blk[2] == 0x48, "q4_0 first byte of the ramp is 0x48 (x=0 -> 8, x=16 -> 4), got %02x", blk[2]);

    std::printf("quant_selftest: %d dot kernels, %d activation kernels, %d dequant types checked, %d failures -> %s\n",
                dots, acts, deq_checked, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
