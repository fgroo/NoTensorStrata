// engine/src/glimmer15/fq4_cpu_avx2_test.cpp
// 0-GPU CPU verification test for FQ4_256 lossless bijection + AVX2 single-row & 4-row dot products.

#include "fq4_cpu_avx2.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::glimmer::fq4_cpu;

int main() {
    std::mt19937 rng(20261221);
    constexpr int K = 6656; // Muse-Glimmer 1.5 n_embd (26 super-blocks)
    constexpr int N = 64;
    constexpr int n_kb = K / 256;
    constexpr int total_blocks = N * n_kb;

    // 1. Test lossless bijection: Meta fractional_q4 (low_nibble_even_col) <-> split-half FQ4_256
    std::vector<uint8_t> meta_p(static_cast<size_t>(total_blocks) * 128);
    std::vector<uint16_t> meta_s(total_blocks), meta_o(total_blocks);
    for (auto& b : meta_p) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::uniform_real_distribution<float> sdist(0.001f, 0.05f), odist(-12.0f, -2.0f);
    for (int i = 0; i < total_blocks; ++i) {
        meta_s[i] = f32_to_fp16_rn(sdist(rng));
        meta_o[i] = f32_to_fp16_rn(odist(rng));
    }

    std::vector<BlockFq4_256> fq4(total_blocks);
    repack_meta_to_fq4(meta_p.data(), meta_s.data(), meta_o.data(), fq4.data(), total_blocks);

    // Verify logical element-by-element equality against Meta's dequant formula
    int elem_err = 0;
    for (int b = 0; b < total_blocks; ++b) {
        const float d = fp16_to_f32(meta_s[b]);
        const float o = fp16_to_f32(meta_o[b]);
        const float d2 = fp16_to_f32(fq4[b].d);
        const float o2 = fp16_to_f32(fq4[b].off);
        if (d != d2 || o != o2) ++elem_err;
        for (int sb = 0; sb < 8; ++sb) {
            for (int j = 0; j < 32; ++j) {
                const uint8_t mb = meta_p[b * 128 + sb * 16 + (j >> 1)];
                const int q_meta = (j & 1) ? (mb >> 4) : (mb & 0x0F);
                const uint8_t fb = fq4[b].qs[sb * 16 + (j & 15)];
                const int q_fq4 = (j >= 16) ? (fb >> 4) : (fb & 0x0F);
                if (q_meta != q_fq4) ++elem_err;
            }
        }
    }

    std::vector<uint8_t> rt_p(meta_p.size());
    std::vector<uint16_t> rt_s(meta_s.size()), rt_o(meta_o.size());
    unpack_fq4_to_meta(fq4.data(), rt_p.data(), rt_s.data(), rt_o.data(), total_blocks);
    const bool rt_ok = (rt_p == meta_p) && (rt_s == meta_s) && (rt_o == meta_o);

    // 2. Test AVX2 single-row and 4-row batched dots vs scalar reference AND Meta raw float dot
    std::vector<float> x_f32(K);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    for (auto& v : x_f32) v = xdist(rng);
    std::vector<BlockQ8_1> x_q8(K / 32);
    quantize_q8_1_row(x_f32.data(), x_q8.data(), K);

    double max_rel_1 = 0.0, max_rel_4 = 0.0, max_rel_f32 = 0.0;
    for (int r = 0; r < N; r += 4) {
        float o4[4] = {};
#if defined(__AVX2__)
        fq4_dot_q8_1_x4_avx2(&fq4[(r + 0) * n_kb], &fq4[(r + 1) * n_kb],
                             &fq4[(r + 2) * n_kb], &fq4[(r + 3) * n_kb],
                             x_q8.data(), K, o4);
#endif
        for (int j = 0; j < 4; ++j) {
            const int row = r + j;
            const float ref = fq4_dot_q8_1_scalar(&fq4[row * n_kb], x_q8.data(), K);
            // Reference against raw Meta float32 dequant dot (normalize by L1 term so cancellation near 0 doesn't inflate rel)
            double raw = 0.0, l1 = 0.0;
            for (int kb = 0; kb < n_kb; ++kb) {
                const float d = fp16_to_f32(meta_s[row * n_kb + kb]);
                const float o = fp16_to_f32(meta_o[row * n_kb + kb]);
                for (int i = 0; i < 256; ++i) {
                    const uint8_t mb = meta_p[(row * n_kb + kb) * 128 + (i >> 1)];
                    const int q = (i & 1) ? (mb >> 4) : (mb & 0x0F);
                    const double term = static_cast<double>((q + o) * d) * static_cast<double>(x_f32[kb * 256 + i]);
                    raw += term;
                    l1 += std::fabs(term);
                }
            }
            const double df = std::fabs(ref - raw) / std::max(1.0, l1);
            if (df > max_rel_f32) max_rel_f32 = df;
#if defined(__AVX2__)
            const float g1 = fq4_dot_q8_1_avx2(&fq4[row * n_kb], x_q8.data(), K);
            const double d1 = std::fabs(g1 - ref) / std::max(1.0f, std::fabs(ref));
            const double d4 = std::fabs(o4[j] - ref) / std::max(1.0f, std::fabs(ref));
            if (d1 > max_rel_1) max_rel_1 = d1;
            if (d4 > max_rel_4) max_rel_4 = d4;
#endif
        }
    }

    const bool ok = (elem_err == 0) && rt_ok && (max_rel_1 < 1e-5) && (max_rel_4 < 1e-5) && (max_rel_f32 < 1e-2);
    std::printf("FQ4_256 CPU test: elem_err=%d roundtrip=%s avx2_x1_rel=%.2e avx2_x4_rel=%.2e q8_vs_f32_l1=%.2e -> %s\n",
                elem_err, rt_ok ? "OK" : "FAIL", max_rel_1, max_rel_4, max_rel_f32, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
