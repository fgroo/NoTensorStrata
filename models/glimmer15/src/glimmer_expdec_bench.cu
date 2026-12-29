// engine/src/glimmer15/glimmer_expdec_bench.cu
// Standalone parity & bandwidth micro-benchmark for dense Wave32 Muse-Glimmer 1.5 EXPDEC kernels.
// Tests all 5 UD-IQ3_XXS / INT4-Q4_K types {Q4_K(12), Q5_K(13), IQ3_XXS(18), IQ3_S(21), IQ2_S(22)}
// at Muse-Glimmer 1.5 shapes (H=6656, I=19968, q_dim=4096, kv_dim=256) and T=1,8,15,16.
//
// Run only when GPU-LOCK is held!

#include "glimmer_hip_compat.cuh"
#include "glimmer_expdec_rdna2.cuh"
#include "glimmer_kernels.cuh"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::glimmer;

namespace {

inline bool is_iq(int gt) { return gt == 18 || gt == 21 || gt == 22; }

inline size_t row_bytes_for(int gt, int n_in) {
    const size_t nkb = static_cast<size_t>(n_in >> 8);
    switch (gt) {
    case 12: return nkb * 144;
    case 13: return nkb * 176;
    case 18: return nkb * 98;
    case 21: return nkb * 110;
    case 22: return nkb * 82;
    default: return 0;
    }
}

inline const char* type_name(int gt) {
    switch (gt) {
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 18: return "IQ3_XXS";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    default: return "?";
    }
}

// Fill quantized buffer with valid random blocks and finite small fp16 scales (0x3800 = 0.5h).
void fill_valid_blocks(int gt, std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t bsz = row_bytes_for(gt, 256);
    const size_t nblocks = buf.size() / bsz;
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(rng() & 0xFFu);
    const uint16_t d_half = 0x2E00u;    // ~0.0625
    const uint16_t dmin_half = 0x2800u; // ~0.03125
    for (size_t b = 0; b < nblocks; ++b) {
        uint8_t* p = buf.data() + b * bsz;
        std::memcpy(p, &d_half, 2);
        if (gt == 12 || gt == 13) std::memcpy(p + 2, &dmin_half, 2);
    }
    (void)n_in; (void)n_out;
}

void run_ref_mmvq(int gt, const void* d_w, const void* d_q8, float* d_y, int K, int N, int T, hipStream_t s) {
    const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nt = std::min(8, T - t0);
        const void* qt = static_cast<const uint8_t*>(d_q8) + static_cast<size_t>(t0) * col_bytes;
        float* yt = d_y + static_cast<size_t>(t0) * N;
        if (is_iq(gt)) strata::kernels::iq_mmvq(gt, d_w, qt, yt, K, N, nt, s);
        else strata::kernels::native_mmvq(gt, d_w, qt, yt, K, N, nt, s);
    }
}

float time_ms(hipStream_t s, int warmup, int reps, const auto& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    hipStreamSynchronize(s);
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, s);
    for (int i = 0; i < reps; ++i) fn();
    hipEventRecord(e1, s);
    hipEventSynchronize(e1);
    float ms = 0.0f;
    hipEventElapsedTime(&ms, e0, e1);
    hipEventDestroy(e0); hipEventDestroy(e1);
    return ms / reps;
}

} // namespace

int main() {
    hipStream_t s = nullptr;
    if (hipStreamCreate(&s) != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed\n");
        return 1;
    }

    const int types[] = {12, 13, 18, 21, 22};
    struct Shape { const char* name; int K, N; };
    const Shape shapes[] = {
        {"attn_k/v", 6656, 256},
        {"attn_q",   6656, 4096},
        {"ffn_gu",   6656, 19968},
        {"ffn_down", 19968, 6656},
    };
    const int ts[] = {1, 8, 15, 16};

    int fails = 0;
    std::printf("=== Phase A: Dense T=1..16 EXPDEC vs iq_mmvq/native_mmvq (8+8 chunked) ===\n");
    for (const auto& sh : shapes) {
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_x(static_cast<size_t>(16) * sh.K);
        for (auto& v : h_x) v = dist(rng);
        float* d_x = nullptr;
        void* d_q8 = nullptr;
        float* d_ref = nullptr;
        float* d_got = nullptr;
        const size_t q8_bytes = strata::kernels::native_q8_1_bytes(sh.K, 16);
        hipMalloc(&d_x, h_x.size() * sizeof(float));
        hipMalloc(&d_q8, q8_bytes);
        hipMalloc(&d_ref, static_cast<size_t>(16) * sh.N * sizeof(float));
        hipMalloc(&d_got, static_cast<size_t>(16) * sh.N * sizeof(float));
        hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
        const size_t col_bytes = strata::kernels::native_q8_1_bytes(sh.K, 1);
        for (int t0 = 0; t0 < 16; t0 += 8) {
            strata::kernels::native_quantize_q8_1(
                d_x + static_cast<size_t>(t0) * sh.K,
                static_cast<uint8_t*>(d_q8) + static_cast<size_t>(t0) * col_bytes,
                sh.K, 8, s);
        }
        hipStreamSynchronize(s);

        for (int gt : types) {
            const size_t wb = static_cast<size_t>(sh.N) * row_bytes_for(gt, sh.K);
            std::vector<uint8_t> h_w(wb);
            fill_valid_blocks(gt, h_w, sh.K, sh.N, 42u + gt * 17u);
            void* d_w = nullptr;
            hipMalloc(&d_w, wb);
            hipMemcpy(d_w, h_w.data(), wb, hipMemcpyHostToDevice);

            for (int T : ts) {
                run_ref_mmvq(gt, d_w, d_q8, d_ref, sh.K, sh.N, T, s);
                expdec::launch_dense_expdec_mmvq(gt, d_w, d_q8, d_got, sh.K, sh.N, T, s);
                hipStreamSynchronize(s);

                std::vector<float> h_ref(static_cast<size_t>(T) * sh.N);
                std::vector<float> h_got(static_cast<size_t>(T) * sh.N);
                hipMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost);
                hipMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), hipMemcpyDeviceToHost);

                double max_abs = 0.0, max_rel = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    const double d = std::fabs(static_cast<double>(h_ref[i]) - static_cast<double>(h_got[i]));
                    const double r = d / std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
                    if (d > max_abs) max_abs = d;
                    if (r > max_rel) max_rel = r;
                }
                const bool ok = std::isfinite(max_rel) && max_rel < 1e-4;
                if (!ok) ++fails;

                const float ms_ref = time_ms(s, 5, 30, [&] { run_ref_mmvq(gt, d_w, d_q8, d_ref, sh.K, sh.N, T, s); });
                const float ms_got = time_ms(s, 5, 30, [&] { expdec::launch_dense_expdec_mmvq(gt, d_w, d_q8, d_got, sh.K, sh.N, T, s); });
                const double gbs = (static_cast<double>(wb) / 1e9) / (ms_got / 1000.0);
                std::printf("  %-8s %-7s T=%2d  ref=%6.1fus  ed=%6.1fus  (%4.2fx)  bw=%5.1f GB/s  max_rel=%.2e  %s\n",
                            sh.name, type_name(gt), T, ms_ref * 1000.0f, ms_got * 1000.0f,
                            ms_ref / ms_got, gbs, max_rel, ok ? "PASS" : "FAIL");
            }
            hipFree(d_w);
        }
        hipFree(d_x); hipFree(d_q8); hipFree(d_ref); hipFree(d_got);
    }

    std::printf("\n=== Phase B: Fused gu+SwiGLU+q8_1 (K=6656, N_ff=19968, T=16) ===\n");
    {
        const int K = 6656, I = 19968, T = 16;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (auto& v : h_x) v = dist(rng);
        float *d_x = nullptr, *d_g = nullptr, *d_u = nullptr, *d_a = nullptr;
        void *d_q8 = nullptr, *d_yq_ref = nullptr, *d_yq_got = nullptr;
        const size_t x_q8_b = strata::kernels::native_q8_1_bytes(K, T);
        const size_t y_q8_b = strata::kernels::native_q8_1_bytes(I, T);
        hipMalloc(&d_x, h_x.size() * sizeof(float));
        hipMalloc(&d_q8, x_q8_b);
        hipMalloc(&d_g, static_cast<size_t>(T) * I * sizeof(float));
        hipMalloc(&d_u, static_cast<size_t>(T) * I * sizeof(float));
        hipMalloc(&d_a, static_cast<size_t>(T) * I * sizeof(float));
        hipMalloc(&d_yq_ref, y_q8_b);
        hipMalloc(&d_yq_got, y_q8_b);
        hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
        const size_t col_b = strata::kernels::native_q8_1_bytes(K, 1);
        for (int t0 = 0; t0 < T; t0 += 8) {
            strata::kernels::native_quantize_q8_1(d_x + static_cast<size_t>(t0) * K,
                static_cast<uint8_t*>(d_q8) + static_cast<size_t>(t0) * col_b, K, 8, s);
        }
        const size_t ycol_b = strata::kernels::native_q8_1_bytes(I, 1);

        for (int gt : types) {
            const size_t wb = static_cast<size_t>(I) * row_bytes_for(gt, K);
            std::vector<uint8_t> hg(wb), hu(wb);
            fill_valid_blocks(gt, hg, K, I, 100u + gt);
            fill_valid_blocks(gt, hu, K, I, 200u + gt);
            void *d_wg = nullptr, *d_wu = nullptr;
            hipMalloc(&d_wg, wb); hipMalloc(&d_wu, wb);
            hipMemcpy(d_wg, hg.data(), wb, hipMemcpyHostToDevice);
            hipMemcpy(d_wu, hu.data(), wb, hipMemcpyHostToDevice);

            auto run_ref = [&] {
                expdec::launch_dense_expdec_mmvq(gt, d_wg, d_q8, d_g, K, I, T, s);
                expdec::launch_dense_expdec_mmvq(gt, d_wu, d_q8, d_u, K, I, T, s);
                kernels::k_swiglu<<<(T * I + 255) / 256, 256, 0, s>>>(d_g, d_u, d_a, T * I);
                for (int t0 = 0; t0 < T; t0 += 8) {
                    strata::kernels::native_quantize_q8_1(d_a + static_cast<size_t>(t0) * I,
                        static_cast<uint8_t*>(d_yq_ref) + static_cast<size_t>(t0) * ycol_b, I, 8, s);
                }
            };
            auto run_fus = [&] {
                expdec::launch_dense_expdec_gu_swiglu_q81(gt, d_wg, d_wu, d_q8, d_yq_got, K, I, T, s);
            };
            run_ref(); run_fus(); hipStreamSynchronize(s);

            std::vector<uint8_t> hr(y_q8_b), hf(y_q8_b);
            hipMemcpy(hr.data(), d_yq_ref, y_q8_b, hipMemcpyDeviceToHost);
            hipMemcpy(hf.data(), d_yq_got, y_q8_b, hipMemcpyDeviceToHost);
            const size_t diff_bytes = [&] {
                size_t d = 0;
                for (size_t i = 0; i < y_q8_b; ++i) d += (hr[i] != hf[i]);
                return d;
            }();
            // Compare qs byte drift (allow <= 1 LSB from expf / rounding difference if any).
            int max_qdiff = 0;
            const size_t nblk = y_q8_b / 36;
            for (size_t b = 0; b < nblk; ++b) {
                for (int j = 0; j < 32; ++j) {
                    const int qr = static_cast<int8_t>(hr[b * 36 + 4 + j]);
                    const int qf = static_cast<int8_t>(hf[b * 36 + 4 + j]);
                    const int df = std::abs(qr - qf);
                    if (df > max_qdiff) max_qdiff = df;
                }
            }
            const bool ok = (max_qdiff <= 1);
            if (!ok) ++fails;
            const float ms_ref = time_ms(s, 3, 20, run_ref);
            const float ms_fus = time_ms(s, 3, 20, run_fus);
            std::printf("  %-7s  sep=%6.1fus  fused=%6.1fus  (%4.2fx)  diff_B=%zu  max_qdiff=%d  %s\n",
                        type_name(gt), ms_ref * 1000.0f, ms_fus * 1000.0f,
                        ms_ref / ms_fus, diff_bytes, max_qdiff, ok ? "PASS" : "FAIL");
            hipFree(d_wg); hipFree(d_wu);
        }
        hipFree(d_x); hipFree(d_q8); hipFree(d_g); hipFree(d_u); hipFree(d_a);
        hipFree(d_yq_ref); hipFree(d_yq_got);
    }

    hipStreamDestroy(s);
    std::printf("\nDONE: %d failure(s)\n", fails);
    return fails == 0 ? 0 : 1;
}

