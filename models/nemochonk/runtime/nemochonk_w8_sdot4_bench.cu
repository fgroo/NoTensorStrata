// nemochonk_w8_sdot4_bench.cu - Standalone RDNA2 (gfx1030/1031/1032) parity, TOPS & HHS sweep bench for NemoChonk-Nano-95B.
// Exercises exact S8_K, S4_K, and MXFP4 weights through:
//   - nemochonk::w8_sdot4::launch_gemm_kb (padded-stride W8_{32,64,128,256} 128x128 strided-B sdot4, zero weight error at 32/64)
//   - nemochonk::w8_sdot4::launch_hhs_gemm (FP16-in / FP16-out rocblas_gemm_ex HHS, SHA-256-verified V2 tuning table)
//   - upstream k_gemm_fdot2_64_r2 (via launch_gemm_q*_wmma_f32 with NCX_RDNA2_W8P=0, NCX_RDNA2_HHS=0)
//
// Usage (wait until GPU is free & hold GPU-LOCK):
//   ./nemochonk_w8_sdot4_bench                # full parity + speed table on all NemoChonk shapes
//   ./nemochonk_w8_sdot4_bench --parity-only  # quick correctness gate
//   ./nemochonk_w8_sdot4_bench --sweep-hhs    # sweep rocBLAS HHS solutions & print V2 tuning table
//   ./nemochonk_w8_sdot4_bench --iters 20
#include "nemochonk_kernels.hpp"
#include "nemochonk_codec.cuh"
#include "nemochonk_pdl.cuh"
#include "strata/core/rocblas_lib_hash.hpp"
#include "strata/kernels/rdna2_sdot4_128t_hsaco.hpp"
#include "strata/kernels/rdna2_sdot4_hsaco.hpp"
#include "../../../engine/src/prefill/rocblas_tuning.hpp"
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <filesystem>
#include <unistd.h>

namespace nemochonk {
#include "nemochonk_w8_sdot4_32_hsaco.hpp"
#include "nemochonk_sdot8_pad_hsaco.hpp"
__device__ __forceinline__ void fwht128_smem(float* s, int tid) {
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const float a = s[tid];
        const float b = s[tid ^ len];
        s[tid] = (tid & len) ? (b - a) : (a + b);
    }
    __syncthreads();
    s[tid] *= 0.08838834764831845f;
    __syncthreads();
}
__device__ __forceinline__ void warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}
template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
#include "nemochonk_sm86_experts.cuh"
#include "nemochonk_sm86_trunk.cuh"
#include "nemochonk_qsub_trunk.cuh"
#include "nemochonk_hip_gemm.cuh"
}  // namespace nemochonk

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void ck(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP FAIL %s: %s\n", msg, hipGetErrorString(e));
        std::exit(2);
    }
}

struct Shape {
    const char* name;
    int N;
    int K;
    int M;
};

static double ref_dot_s8(const int8_t* q, const float* sc, const __nv_bfloat16* x, int n, int m, int K,
                         bool fwht, bool act, float cs) {
    std::vector<float> xv(K);
    for (int k = 0; k < K; ++k) {
        float f = __bfloat162float(x[(size_t)m * K + k]);
        if (act) {
            float c = cs * std::tanh(f / cs);
            float r = c > 0.f ? c : 0.f;
            f = r * r;
        }
        xv[k] = f;
    }
    if (fwht) {
        for (int b = 0; b < K; b += 128) {
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += 2 * len) {
                    for (int j = 0; j < len; ++j) {
                        float u = xv[b + i + j], v = xv[b + i + j + len];
                        xv[b + i + j] = u + v;
                        xv[b + i + j + len] = u - v;
                    }
                }
            }
            const float s = 1.0f / std::sqrt(128.0f);
            for (int i = 0; i < 128; ++i) xv[b + i] *= s;
        }
    }
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        acc += (double)q[(size_t)n * K + k] * (double)sc[(size_t)n * (K / 64) + k / 64] * (double)xv[k];
    }
    return acc;
}

static float bench_ms(hipStream_t st, int warmup, int iters, auto&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    ck(hipStreamSynchronize(st), "warmup sync");
    hipEvent_t e0, e1;
    ck(hipEventCreate(&e0), "e0");
    ck(hipEventCreate(&e1), "e1");
    ck(hipEventRecord(e0, st), "rec0");
    for (int i = 0; i < iters; ++i) fn();
    ck(hipEventRecord(e1, st), "rec1");
    ck(hipEventSynchronize(e1), "sync1");
    float ms = 0.f;
    ck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    hipEventDestroy(e0);
    hipEventDestroy(e1);
    return ms / (float)iters;
}

static void rel_err(const std::vector<float>& ref, const std::vector<float>& got, double& rel_l1, double& max_abs) {
    double num = 0.0, den = 0.0;
    max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::fabs((double)got[i] - (double)ref[i]);
        num += d;
        den += std::fabs((double)ref[i]);
        if (d > max_abs) max_abs = d;
    }
    rel_l1 = (den > 0.0) ? (num / den) : num;
}

static void run_parity(hipStream_t st) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> i8d(-120, 120);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::uniform_int_distribution<int> expd(123, 130);

    const int M = 128, N = 256, K = 1024;
    std::vector<__nv_bfloat16> hx((size_t)M * K);
    for (auto& v : hx) v = __float2bfloat16(dist(rng));

    // S8_K
    std::vector<int8_t> hs8_q((size_t)N * K);
    std::vector<float> hs8_sc((size_t)N * (K / 64));
    for (auto& v : hs8_q) v = (int8_t)i8d(rng);
    for (auto& v : hs8_sc) v = 0.01f + 0.02f * std::fabs(dist(rng));

    // S4_K
    std::vector<uint8_t> hs4_raw((size_t)N * (K / 2));
    std::vector<uint16_t> hs4_sd((size_t)N * (K / 256));
    std::vector<uint32_t> hs4_su((size_t)N * (K / 256));
    for (auto& v : hs4_raw) v = (uint8_t)u8d(rng);
    for (auto& v : hs4_sd) v = __half_as_ushort(__float2half(0.25f + 0.5f * std::fabs(dist(rng))));
    for (auto& v : hs4_su) {
        uint32_t b0 = 64 + (u8d(rng) & 127), b1 = 64 + (u8d(rng) & 127);
        uint32_t b2 = 64 + (u8d(rng) & 127), b3 = 64 + (u8d(rng) & 127);
        v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    // MXFP4
    std::vector<uint8_t> hmx_raw((size_t)N * (K / 2));
    std::vector<uint8_t> hmx_esc((size_t)N * (K / 32));
    for (auto& v : hmx_raw) v = (uint8_t)u8d(rng);
    for (auto& v : hmx_esc) v = (uint8_t)expd(rng);

    __nv_bfloat16* dx = nullptr;
    int8_t* ds8_q = nullptr; float* ds8_sc = nullptr;
    uint8_t* ds4_raw = nullptr; uint16_t* ds4_sd = nullptr; uint32_t* ds4_su = nullptr;
    uint8_t* dmx_raw = nullptr; uint8_t* dmx_esc = nullptr;
    float* dy = nullptr;
    ck(hipMalloc(&dx, hx.size() * 2), "dx");
    ck(hipMalloc(&ds8_q, hs8_q.size()), "ds8q");
    ck(hipMalloc(&ds8_sc, hs8_sc.size() * 4), "ds8sc");
    ck(hipMalloc(&ds4_raw, hs4_raw.size()), "ds4r");
    ck(hipMalloc(&ds4_sd, hs4_sd.size() * 2), "ds4sd");
    ck(hipMalloc(&ds4_su, hs4_su.size() * 4), "ds4su");
    ck(hipMalloc(&dmx_raw, hmx_raw.size()), "dmxr");
    ck(hipMalloc(&dmx_esc, hmx_esc.size()), "dmxe");
    ck(hipMalloc(&dy, (size_t)M * N * 4), "dy");

    ck(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "cp x");
    ck(hipMemcpy(ds8_q, hs8_q.data(), hs8_q.size(), hipMemcpyHostToDevice), "cp s8q");
    ck(hipMemcpy(ds8_sc, hs8_sc.data(), hs8_sc.size() * 4, hipMemcpyHostToDevice), "cp s8sc");
    ck(hipMemcpy(ds4_raw, hs4_raw.data(), hs4_raw.size(), hipMemcpyHostToDevice), "cp s4r");
    ck(hipMemcpy(ds4_sd, hs4_sd.data(), hs4_sd.size() * 2, hipMemcpyHostToDevice), "cp s4sd");
    ck(hipMemcpy(ds4_su, hs4_su.data(), hs4_su.size() * 4, hipMemcpyHostToDevice), "cp s4su");
    ck(hipMemcpy(dmx_raw, hmx_raw.data(), hmx_raw.size(), hipMemcpyHostToDevice), "cp mxr");
    ck(hipMemcpy(dmx_esc, hmx_esc.data(), hmx_esc.size(), hipMemcpyHostToDevice), "cp mxe");

    std::vector<float> ref_hhs((size_t)M * N), got((size_t)M * N);
    auto check_fmt = [&](const char* label, int code, const void* wr, const float* ws,
                         const uint8_t* wh, const uint16_t* wsd, const uint32_t* wsu, bool fwht, bool act) {
        ck(hipMemsetAsync(dy, 0, (size_t)M * N * 4, st), "zero y");
        bool ok_h = nemochonk::w8_sdot4::launch_hhs_gemm<float>(code, wr, ws, wh, wsd, wsu, dx, M, N, K, fwht, act, 16.0f, dy, st, true);
        ck(hipStreamSynchronize(st), "sync hhs");
        ck(hipMemcpy(ref_hhs.data(), dy, ref_hhs.size() * 4, hipMemcpyDeviceToHost), "cp hhs");
        if (!ok_h) { std::printf("  [SKIP] %s HHS failed\n", label); return; }
        for (int kb : {32, 64, 128, 256}) {
            ck(hipMemsetAsync(dy, 0, (size_t)M * N * 4, st), "zero y");
            bool ok = nemochonk::w8_sdot4::launch_gemm_kb<float>(code, wr, ws, wh, wsd, wsu, dx, M, N, K, fwht, act, 16.0f, kb, dy, st, 0);
            ck(hipStreamSynchronize(st), "sync w8_sdot4");
            ck(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost), "cp got");
            double rl1 = 0, mx = 0;
            rel_err(ref_hhs, got, rl1, mx);
            std::vector<float> got_t((size_t)M * N);
            ck(hipMemsetAsync(dy, 0, (size_t)M * N * 4, st), "zero yt");
            bool okt = nemochonk::w8_sdot4::launch_gemm_kb<float>(code, wr, ws, wh, wsd, wsu, dx, M, N, K, fwht, act, 16.0f, kb, dy, st, 1);
            ck(hipStreamSynchronize(st), "sync w8_sdot4_t");
            ck(hipMemcpy(got_t.data(), dy, got_t.size() * 4, hipMemcpyDeviceToHost), "cp gott");
            double rl1_t = 0, mx_t = 0;
            rel_err(got, got_t, rl1_t, mx_t);
            std::printf("  %-14s w8p%-3d ok=%d/%d fwht=%d act=%d  rel_l1=%.4e  max_abs=%.4e  128t_vs_128=%.2e\n",
                        label, kb, (int)ok, (int)okt, (int)fwht, (int)act, rl1, mx, mx_t);
        }
    };

    std::printf("=== PARITY (M=%d N=%d K=%d vs HHS FP16) ===\n", M, N, K);
    check_fmt("S8_K", nemochonk::DC_S8, ds8_q, ds8_sc, nullptr, nullptr, nullptr, false, false);
    check_fmt("S8_K+fwht+act", nemochonk::DC_S8, ds8_q, ds8_sc, nullptr, nullptr, nullptr, true, true);
    check_fmt("S4_K", nemochonk::DC_S4, ds4_raw, nullptr, nullptr, ds4_sd, ds4_su, false, false);
    check_fmt("S4_K+fwht+act", nemochonk::DC_S4, ds4_raw, nullptr, nullptr, ds4_sd, ds4_su, true, true);
    // Opt-in W4A4 sdot8 + FWHT128 + sparse outlier split check on uniform S4_K
    for (int out_on : {0, 1}) {
        for (int kb : {64, 256}) {
            ck(hipMemsetAsync(dy, 0, (size_t)M * N * 4, st), "zero y");
            bool ok = nemochonk::sdot8x::launch_gemm_kb<float>(nemochonk::DC_S4, ds4_raw, nullptr, ds4_sd, ds4_su, dx, M, N, K, true, false, 16.0f, kb, out_on != 0, dy, st);
            ck(hipStreamSynchronize(st), "sync s8");
            ck(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost), "cp s8");
            nemochonk::w8_sdot4::launch_hhs_gemm<float>(nemochonk::DC_S4, ds4_raw, nullptr, nullptr, ds4_sd, ds4_su, dx, M, N, K, true, false, 16.0f, dy, st, true);
            ck(hipStreamSynchronize(st), "sync s4ref");
            ck(hipMemcpy(ref_hhs.data(), dy, ref_hhs.size() * 4, hipMemcpyDeviceToHost), "cp s4ref");
            double rl1 = 0, mx = 0;
            rel_err(ref_hhs, got, rl1, mx);
            std::printf("  %-14s s8-%-3d ok=%d fwht=1 out=%d  rel_l1=%.4e  max_abs=%.4e\n",
                        "S4_K(W4A4)", kb, (int)ok, out_on, rl1, mx);
        }
    }
    check_fmt("MXFP4", nemochonk::DC_MX, dmx_raw, nullptr, dmx_esc, nullptr, nullptr, false, false);
    check_fmt("MXFP4+fwht", nemochonk::DC_MX, dmx_raw, nullptr, dmx_esc, nullptr, nullptr, true, false);

    // Quick S8_K exact double check on a few elements
    double d_max = 0.0;
    for (int m : {0, 7, 63, 127}) {
        double r = ref_dot_s8(hs8_q.data(), hs8_sc.data(), hx.data(), 3, m, K, true, true, 16.0f);
        d_max = std::max(d_max, std::fabs(r - (double)ref_hhs[(size_t)m * N + 3]));
    }
    std::printf("  [CPU f64 ref vs HHS on S8_K+fwht+act] max_abs=%.4e\n", d_max);

    hipFree(dx); hipFree(ds8_q); hipFree(ds8_sc); hipFree(ds4_raw); hipFree(ds4_sd); hipFree(ds4_su);
    hipFree(dmx_raw); hipFree(dmx_esc); hipFree(dy);
}

static void run_bench_or_sweep(hipStream_t st, bool sweep_hhs, int iters) {
    const Shape shapes[] = {
        {"W1_exp",    4096,  768,  512},
        {"W2_exp",     768, 4096,  512},
        {"GDP_o",     3072, 1536, 1024},
        {"DSA_q",     4096, 3072, 1024},
        {"DSA_o",     3072, 4096, 1024},
        {"FFN_up",   12288, 3072, 1024},
        {"FFN_dn",    3072,12288, 1024},
        {"GDP_qkv",  16896, 3072, 1024},
        {"LM_slice", 32768, 3072, 1024},
    };
    const int maxM = 2048, maxN = 32768, maxK = 12288;
    __nv_bfloat16* dx = nullptr;
    int8_t* dq = nullptr; float* dsc = nullptr;
    uint8_t* dmx = nullptr; uint8_t* dmxe = nullptr;
    uint8_t* ds4 = nullptr; uint16_t* ds4d = nullptr; uint32_t* ds4u = nullptr;
    float* dy = nullptr;
    ck(hipMalloc(&dx, (size_t)maxM * maxK * 2), "dx");
    ck(hipMalloc(&dq, (size_t)maxN * 3072), "dq");
    ck(hipMalloc(&dsc, (size_t)maxN * 192 * 4), "dsc");
    ck(hipMalloc(&dmx, (size_t)maxN * 3072 / 2), "dmx");
    ck(hipMalloc(&dmxe, (size_t)maxN * 3072 / 32), "dmxe");
    ck(hipMalloc(&ds4, (size_t)maxN * 3072 / 2), "ds4");
    ck(hipMalloc(&ds4d, (size_t)maxN * 48 * 2), "ds4d");
    ck(hipMalloc(&ds4u, (size_t)maxN * 48 * 4), "ds4u");
    ck(hipMalloc(&dy, (size_t)maxM * maxN * 4), "dy");

    if (sweep_hhs) {
        hipDeviceProp_t p{};
        hipGetDeviceProperties(&p, 0);
        std::string arch = p.gcnArchName;
        if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
        char ver_buf[128] = {};
        rocblas_get_version_string(ver_buf, sizeof(ver_buf));
        std::string lib_hash = strata::core::rocblas_fp::rocblas_lib_sha256_16(
            reinterpret_cast<const void*>(&rocblas_get_version_string));
        std::string os_tag = strata::core::rocblas_fp::current_os_tag();
        std::printf("STRATA_ROCBLAS_TUNING_V2 %s %s os=%s lib=%s mp=%d\n",
                    arch.c_str(), ver_buf, os_tag.c_str(), lib_hash.c_str(), p.multiProcessorCount);
        auto& hs = nemochonk::w8_sdot4::hhs_state();
        nemochonk::w8_sdot4::hhs_load_table(hs);
        rocblas_set_stream(hs.rb, st);
        for (const auto& s : shapes) {
            if (s.N == 32768) continue;
            for (int M : {256, 512, 1024, 2048}) {
                const int nn = s.N, K = s.K;
                _Float16 *w16 = nullptr, *x16 = nullptr, *y16 = nullptr;
                ck(hipMalloc(&w16, (size_t)nn * K * 2), "w16");
                ck(hipMalloc(&x16, (size_t)M * K * 2), "x16");
                ck(hipMalloc(&y16, (size_t)M * nn * 2), "y16");
                rocblas_int sz = 0;
                const float alpha = 1.f, beta = 0.f;
                rocblas_gemm_ex_get_solutions(
                    hs.rb, rocblas_operation_transpose, rocblas_operation_none, nn, M, K, &alpha,
                    w16, rocblas_datatype_f16_r, K, x16, rocblas_datatype_f16_r, K, &beta,
                    y16, rocblas_datatype_f16_r, nn, y16, rocblas_datatype_f16_r, nn,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, rocblas_gemm_flags_none, nullptr, &sz);
                std::vector<rocblas_int> sols(sz);
                if (sz > 0) {
                    rocblas_gemm_ex_get_solutions(
                        hs.rb, rocblas_operation_transpose, rocblas_operation_none, nn, M, K, &alpha,
                        w16, rocblas_datatype_f16_r, K, x16, rocblas_datatype_f16_r, K, &beta,
                        y16, rocblas_datatype_f16_r, nn, y16, rocblas_datatype_f16_r, nn,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, rocblas_gemm_flags_none, sols.data(), &sz);
                }
                float def_ms = bench_ms(st, 2, 5, [&] {
                    rocblas_gemm_ex(hs.rb, rocblas_operation_transpose, rocblas_operation_none, nn, M, K, &alpha,
                        w16, rocblas_datatype_f16_r, K, x16, rocblas_datatype_f16_r, K, &beta,
                        y16, rocblas_datatype_f16_r, nn, y16, rocblas_datatype_f16_r, nn,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, rocblas_gemm_flags_none);
                });
                float best_ms = def_ms;
                int best_sol = 0;
                for (rocblas_int sol : sols) {
                    if (rocblas_gemm_ex(hs.rb, rocblas_operation_transpose, rocblas_operation_none, nn, M, K, &alpha,
                            w16, rocblas_datatype_f16_r, K, x16, rocblas_datatype_f16_r, K, &beta,
                            y16, rocblas_datatype_f16_r, nn, y16, rocblas_datatype_f16_r, nn,
                            rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, rocblas_gemm_flags_none) != rocblas_status_success) continue;
                    float ms = bench_ms(st, 1, 3, [&] {
                        rocblas_gemm_ex(hs.rb, rocblas_operation_transpose, rocblas_operation_none, nn, M, K, &alpha,
                            w16, rocblas_datatype_f16_r, K, x16, rocblas_datatype_f16_r, K, &beta,
                            y16, rocblas_datatype_f16_r, nn, y16, rocblas_datatype_f16_r, nn,
                            rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, rocblas_gemm_flags_none);
                    });
                    if (ms < best_ms) { best_ms = ms; best_sol = (int)sol; }
                }
                if (best_sol != 0 && best_ms < def_ms * 0.985f) {
                    std::printf("f16o %d %d %d %d %d   # %s %.3f ms -> %.3f ms (%.2fx)\n",
                                nn, K, nn, M, best_sol, s.name, def_ms, best_ms, def_ms / best_ms);
                } else {
                    std::printf("f16o %d %d %d %d default   # %s %.3f ms\n", nn, K, nn, M, s.name, def_ms);
                }
                hipFree(w16); hipFree(x16); hipFree(y16);
            }
        }
    } else {
        std::printf("\n=== E2E SPEED (ms / TOPS, iters=%d) ===\n", iters);
        nemochonk::set_gemm_wmma(true);
        for (const auto& s : shapes) {
            if ((size_t)s.N * s.K > (size_t)maxN * 3072) continue;
            const double ops = 2.0 * (double)s.M * (double)s.N * (double)s.K;
            float ms_fdot2 = bench_ms(st, 3, iters, [&] {
                nemochonk::hipgemm::launch_hip_gemm_impl<nemochonk::DC_S8, float>(dq, dsc, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, dy, st);
            });
            float ms_hhs = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_hhs_gemm<float>(nemochonk::DC_S8, dq, dsc, nullptr, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, dy, st, true);
            });
            float ms_s8_64 = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_gemm_kb<float>(nemochonk::DC_S8, dq, dsc, nullptr, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, 64, dy, st, 0);
            });
            float ms_s8_64t = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_gemm_kb<float>(nemochonk::DC_S8, dq, dsc, nullptr, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, 64, dy, st, 1);
            });
            float ms_s8_256 = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_gemm_kb<float>(nemochonk::DC_S8, dq, dsc, nullptr, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, 256, dy, st, 0);
            });
            float ms_s8_256t = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_gemm_kb<float>(nemochonk::DC_S8, dq, dsc, nullptr, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, 256, dy, st, 1);
            });
            float ms_s4_64 = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_gemm_kb<float>(nemochonk::DC_S4, ds4, nullptr, nullptr, ds4d, ds4u, dx, s.M, s.N, s.K, true, false, 16.f, 64, dy, st, 0);
            });
            float ms_mx_32 = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_gemm_kb<float>(nemochonk::DC_MX, dmx, nullptr, dmxe, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, 32, dy, st, 0);
            });
            float ms_mx_32t = bench_ms(st, 3, iters, [&] {
                nemochonk::w8_sdot4::launch_gemm_kb<float>(nemochonk::DC_MX, dmx, nullptr, dmxe, nullptr, nullptr, dx, s.M, s.N, s.K, true, false, 16.f, 32, dy, st, 1);
            });
            float ms_s8_w4_64 = bench_ms(st, 3, iters, [&] {
                nemochonk::sdot8x::launch_gemm_kb<float>(nemochonk::DC_S4, ds4, nullptr, ds4d, ds4u, dx, s.M, s.N, s.K, true, false, 16.f, 64, true, dy, st);
            });
            std::printf("  %-9s %5dx%-5d M=%4d | fdot2 %5.2f(%4.1fT) | HHS %5.2f(%4.1fT) | S8p64 %5.2f(%4.1fT) | S8p256 %5.2f(%4.1fT) | S4p64 %5.2f(%4.1fT) | MXp32 %5.2f(%4.1fT) | S4_sdot8 %5.2f(%4.1fT)\n",
                        s.name, s.N, s.K, s.M,
                        ms_fdot2, ops / (ms_fdot2 * 1e9),
                        ms_hhs, ops / (ms_hhs * 1e9),
                        ms_s8_64, ops / (ms_s8_64 * 1e9),
                        ms_s8_256, ops / (ms_s8_256 * 1e9),
                        ms_s4_64, ops / (ms_s4_64 * 1e9),
                        ms_mx_32, ops / (ms_mx_32 * 1e9),
                        ms_s8_w4_64, ops / (ms_s8_w4_64 * 1e9));
            std::printf("  %-9s %5dx%-5d M=%4d | t64 %5.2f(%4.1fT) | t256 %5.2f(%4.1fT) | mxt32 %5.2f(%4.1fT)\n",
                        s.name, s.N, s.K, s.M,
                        ms_s8_64t, ops / (ms_s8_64t * 1e9),
                        ms_s8_256t, ops / (ms_s8_256t * 1e9),
                        ms_mx_32t, ops / (ms_mx_32t * 1e9));
        }
    }

    hipFree(dx); hipFree(dq); hipFree(dsc); hipFree(dmx); hipFree(dmxe);
    hipFree(ds4); hipFree(ds4d); hipFree(ds4u); hipFree(dy);
}

int main(int argc, char** argv) {
    bool parity_only = false, sweep_hhs = false;
    int iters = 10;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--parity-only")) parity_only = true;
        else if (!std::strcmp(argv[i], "--sweep-hhs")) sweep_hhs = true;
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    hipStream_t st = nullptr;
    ck(hipStreamCreate(&st), "stream");
    if (!sweep_hhs) run_parity(st);
    if (!parity_only) run_bench_or_sweep(st, sweep_hhs, iters);
    hipStreamDestroy(st);
    return 0;
}
