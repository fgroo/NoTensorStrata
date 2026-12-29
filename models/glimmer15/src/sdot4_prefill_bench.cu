// engine/src/glimmer15/sdot4_prefill_bench.cu
// 4-way prefill GEMM comparator & parity bench on RX 6800 (gfx1030):
//   1. f16_rocblas     : k_fq4_dequant_f16 + hipblasGemmEx(HIP_R_16F -> FP32)
//   2. fq4_sdot4_f32   : k_fq4_sdot4_gemm_f32 (Wave32 64x64x32 sdot4, 0.0000 weight err, 0 INT32 HBM)
//   3. i8_rocblas_row  : k_fq4_dequant_i8_perrow + hipblasGemmEx(HIP_R_8I -> HIP_R_32I) + rescale
//   4. i8_rocblas_k256 : lossless q-8 K_grp=256 hipblasGemmEx(HIP_R_8I -> HIP_R_32I) + accum
//
// Tests BOTH Muse-Glimmer 1.5 dense shapes and Qwen4-35B-A3B's #1 dense prefill shape (2048x8192).
// Compile-verified 0-GPU; run once GPU-LOCK clears and user lifts 0-GPU hold.

#include "glimmer_hip_compat.cuh"
#include "glimmer_int4_rdna2.cuh"
#include "glimmer_sdot4_prefill.cuh"
#include "fq4_cpu_avx2.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/rdna2_sdot4_dense.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::glimmer;

namespace {

inline void hck(hipError_t e, int line) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error line %d: %s\n", line, hipGetErrorString(e));
        std::exit(2);
    }
}
inline void bck(hipblasStatus_t s, int line) {
    if (s != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "hipBLAS error line %d: %d\n", line, static_cast<int>(s));
        std::exit(3);
    }
}
#define HCK(x) hck((x), __LINE__)
#define BCK(x) bck((x), __LINE__)

struct Shape {
    const char* name;
    int n_in;
    int n_out;
    int T;
};

double rel_l1(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        num += std::fabs(double(got[i]) - double(ref[i]));
        den += std::fabs(double(ref[i]));
    }
    return den > 0.0 ? num / den : num;
}

void fill_fq4(std::mt19937& rng, int n_in, int n_out, std::vector<fq4_cpu::BlockFq4_256>& w) {
    const int n_kb = n_in >> 8;
    const size_t n_blk = static_cast<size_t>(n_out) * n_kb;
    w.resize(n_blk);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.004f, 0.03f);
    std::uniform_real_distribution<float> od(-8.2f, -6.8f);
    for (size_t i = 0; i < n_blk; ++i) {
        w[i].d = fq4_cpu::f32_to_fp16_rn(sd(rng));
        w[i].off = fq4_cpu::f32_to_fp16_rn(od(rng));
        for (int j = 0; j < 128; ++j) w[i].qs[j] = static_cast<uint8_t>(bd(rng));
    }
}

__global__ void k_f32_to_f16_b(const float* __restrict__ x, __half* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

__global__ void k_quant_q8_1_all(const float* __restrict__ x, fq4::Fq4Q8_1* __restrict__ y, int n_q8) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const float v = x[(static_cast<size_t>(t) * n_q8 + b) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float d_f = amax / 127.0f;
    const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v / d_f))) : 0;
    int s = q;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor(s, d, 32);
    fq4::Fq4Q8_1* out = y + static_cast<size_t>(t) * n_q8 + b;
    out->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) out->ds = __floats2half2_rn(d_f, static_cast<float>(s) * d_f);
}

static hipFunction_t g_asm_fn = nullptr;
static hipFunction_t g_asm128x64_fn = nullptr;
static hipFunction_t g_asm128_fn = nullptr;
static hipFunction_t g_asm_old64_fn = nullptr;
static hipFunction_t g_asm_old128_fn = nullptr;
static hipFunction_t g_q8b_128x64_fn = nullptr;
static hipFunction_t g_q8b_128_fn = nullptr;
static hipFunction_t g_i4_128x64_fn = nullptr;
static hipFunction_t g_i4_128_fn = nullptr;
static hipFunction_t g_fq4_128t_fn = nullptr;
static hipFunction_t g_i4_128t_fn = nullptr;
static bool g_with_i8 = false;
static bool g_with_cpp = false;
static bool g_with_w8 = false;

struct __attribute__((packed)) BlockQ8_256 {
    float d;
    float s;
    int8_t qs[256];
};
static_assert(sizeof(BlockQ8_256) == 264, "BlockQ8_256 must be 264 bytes");

struct __attribute__((packed)) BlockQ4_256 {
    float d;
    float s;
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_256) == 136, "BlockQ4_256 must be 136 bytes");

void quantize_q8_256_row(const float* x, BlockQ8_256* out, int n) {
    const int n_kb = n >> 8;
    for (int kb = 0; kb < n_kb; ++kb) {
        const float* xp = x + kb * 256;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::fmax(amax, std::fabs(xp[i]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum = 0;
        for (int i = 0; i < 256; ++i) {
            int q = static_cast<int>(std::lrintf(xp[i] * inv));
            q = std::max(-127, std::min(127, q));
            out[kb].qs[i] = static_cast<int8_t>(q);
            sum += q;
        }
        out[kb].d = d;
        out[kb].s = static_cast<float>(sum) * d;
    }
}

float fq4_dot_q8_256_scalar(const fq4_cpu::BlockFq4_256* w, const BlockQ8_256* x, int n) {
    const int n_kb = n >> 8;
    float acc = 0.0f;
    for (int kb = 0; kb < n_kb; ++kb) {
        const float dw = fq4_cpu::fp16_to_f32(w[kb].d);
        const float doff = dw * fq4_cpu::fp16_to_f32(w[kb].off);
        int ci = 0;
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* wq = w[kb].qs + sb * 16;
            const int8_t* xq = x[kb].qs + sb * 32;
            for (int j = 0; j < 16; ++j) {
                ci += int(wq[j] & 0xF) * int(xq[j]);
                ci += int(wq[j] >> 4) * int(xq[j + 16]);
            }
        }
        acc += (dw * x[kb].d) * static_cast<float>(ci) + doff * x[kb].s;
    }
    return acc;
}

void quantize_q4_256_row(const float* x, BlockQ4_256* out, int n) {
    const int n_kb = n >> 8;
    for (int kb = 0; kb < n_kb; ++kb) {
        const float* xp = x + kb * 256;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::fmax(amax, std::fabs(xp[i]));
        const float d = amax / 7.0f;
        const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        int sum = 0;
        for (int sb = 0; sb < 8; ++sb) {
            for (int j = 0; j < 16; ++j) {
                int q0 = static_cast<int>(std::lrintf(xp[sb * 32 + j] * inv));
                int q1 = static_cast<int>(std::lrintf(xp[sb * 32 + j + 16] * inv));
                q0 = std::max(-7, std::min(7, q0));
                q1 = std::max(-7, std::min(7, q1));
                sum += q0 + q1;
                out[kb].qs[sb * 16 + j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
        out[kb].d = d;
        out[kb].s = static_cast<float>(sum) * d;
    }
}

float fq4_dot_q4_256_scalar(const fq4_cpu::BlockFq4_256* w, const BlockQ4_256* x, int n) {
    const int n_kb = n >> 8;
    float acc = 0.0f;
    for (int kb = 0; kb < n_kb; ++kb) {
        const float dw = fq4_cpu::fp16_to_f32(w[kb].d);
        const float doff = dw * (fq4_cpu::fp16_to_f32(w[kb].off) + 8.0f);
        int ci = 0;
        for (int i = 0; i < 128; ++i) {
            const uint8_t wb = w[kb].qs[i] ^ 0x88u;
            const uint8_t xb = x[kb].qs[i];
            int w0 = static_cast<int>(wb & 0xF); if (w0 >= 8) w0 -= 16;
            int w1 = static_cast<int>(wb >> 4);  if (w1 >= 8) w1 -= 16;
            int x0 = static_cast<int>(xb & 0xF); if (x0 >= 8) x0 -= 16;
            int x1 = static_cast<int>(xb >> 4);  if (x1 >= 8) x1 -= 16;
            ci += w0 * x0 + w1 * x1;
        }
        acc += (dw * x[kb].d) * static_cast<float>(ci) + doff * x[kb].s;
    }
    return acc;
}

__global__ void k_quant_q8_256(const float* __restrict__ x, BlockQ8_256* __restrict__ y, int n_kb) {
    const int kb = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const float* xp = x + (static_cast<size_t>(t) * n_kb + kb) * 256;
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = xp[i * 32 + lane];
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float d_f = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    BlockQ8_256* out = y + static_cast<size_t>(t) * n_kb + kb;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v[i] * inv))) : 0;
        out->qs[i * 32 + lane] = static_cast<int8_t>(q);
        s += q;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor(s, d, 32);
    if (lane == 0) {
        out->d = d_f;
        out->s = static_cast<float>(s) * d_f;
    }
}

__global__ void k_quant_q4_256(const float* __restrict__ x, BlockQ4_256* __restrict__ y, int n_kb) {
    const int kb = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int j = lane & 15;
    const int h = lane >> 4;
    const float* xp = x + (static_cast<size_t>(t) * n_kb + kb) * 256;
    float v0[4], v1[4];
    float amax = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 2 + h;
        v0[p] = xp[sb * 32 + j];
        v1[p] = xp[sb * 32 + j + 16];
        amax = fmaxf(amax, fmaxf(fabsf(v0[p]), fabsf(v1[p])));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float d_f = amax / 7.0f;
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    BlockQ4_256* out = y + static_cast<size_t>(t) * n_kb + kb;
    int s = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 2 + h;
        const int q0 = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(v0[p] * inv))) : 0;
        const int q1 = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(v1[p] * inv))) : 0;
        out->qs[sb * 16 + j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        s += q0 + q1;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor(s, d, 32);
    if (lane == 0) {
        out->d = d_f;
        out->s = static_cast<float>(s) * d_f;
    }
}

// Verified gfx1030 + rocBLAS 5.10.0.cd3e9b12c61-dirty HHS solution indices from:
//   - tools/tensile/gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-glimmer.txt
//   - terminal/tools/hip/gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-q4lite.txt
// Returns 0 when rocBLAS default is best or no entry exists for the shape.
inline int tuned_hhs_solution(int N, int K, int T) noexcept {
    // Muse-Glimmer 1.5 dense shapes
    if (N == 6656  && K == 19968) return (T <= 1024) ? -1086326315 : -1086326299;
    if (N == 19968 && K == 6656)  return (T <= 512)  ? -1086326315 : -1086326299;
    if (N == 4096  && K == 6656)  return (T <= 1024) ? -1086326281 : -1086326283;
    if (N == 6656  && K == 4096)  return (T <= 1024) ? -1086326283 : -1086326315;
    // Qwen4-35B-A3B dense shapes (q4lite table)
    if (N == 8192  && K == 2048)  return 0;
    if (N == 4096  && K == 2048)  return (T == 1024) ? -1086326281 : (T == 2048 ? -1086326283 : 0);
    if (N == 2048  && K == 4096)  return (T == 1024) ? -1086326504 : (T == 2048 ? -1086326281 : 0);
    return 0;
}

inline void rbck(rocblas_status s, int line) {
    if (s != rocblas_status_success) {
        std::fprintf(stderr, "rocBLAS error line %d: %d\n", line, static_cast<int>(s));
        std::exit(4);
    }
}
#define RBCK(x) rbck((x), __LINE__)

inline void launch_asm_tile(hipFunction_t fn, int bm, int bn, const void* W, const void* X, float* Y, int n_in, int n_out, int T, int threads = 256) {
    struct __attribute__((packed)) Args {
        const void* w;
        const void* x;
        float* y;
        int n_in;
        int n_out;
        int T;
    } args{W, X, Y, n_in, n_out, T};
    size_t arg_sz = sizeof(args);
    void* cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,    &arg_sz,
        HIP_LAUNCH_PARAM_END
    };
    HCK(hipModuleLaunchKernel(fn,
                              (n_out + bm - 1) / bm, (T + bn - 1) / bn, 1,
                              threads, 1, 1,
                              0, nullptr, nullptr, cfg));
}

inline void launch_asm_micro(const void* W, const void* X, float* Y, int n_in, int n_out, int T) {
    launch_asm_tile(g_asm_fn, 64, 64, W, X, Y, n_in, n_out, T);
}

int run_parity(hipblasHandle_t h, int n_in, int n_out, int T, std::mt19937& rng, bool run_i8 = true) {
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    std::vector<fq4_cpu::BlockFq4_256> h_w;
    fill_fq4(rng, n_in, n_out, h_w);
    std::vector<float> h_x(static_cast<size_t>(T) * n_in);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : h_x) v = nd(rng);
    std::vector<fq4_cpu::BlockQ8_1> h_xq(static_cast<size_t>(T) * n_q8);
    for (int t = 0; t < T; ++t) {
        fq4_cpu::quantize_q8_1_row(h_x.data() + static_cast<size_t>(t) * n_in,
                                   h_xq.data() + static_cast<size_t>(t) * n_q8, n_in);
    }

    // FP32 exact reference over FQ4_256 weights and FP32 activations
    std::vector<float> ref_f32(static_cast<size_t>(T) * n_out, 0.0f);
    std::vector<float> ref_q8(static_cast<size_t>(T) * n_out, 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* x = h_x.data() + static_cast<size_t>(t) * n_in;
        const auto* xq = h_xq.data() + static_cast<size_t>(t) * n_q8;
        for (int r = 0; r < n_out; ++r) {
            const auto* wb = h_w.data() + static_cast<size_t>(r) * n_kb;
            ref_q8[static_cast<size_t>(t) * n_out + r] = fq4_cpu::fq4_dot_q8_1_scalar(wb, xq, n_in);
            double acc = 0.0;
            for (int kb = 0; kb < n_kb; ++kb) {
                const float d = fq4_cpu::fp16_to_f32(wb[kb].d);
                const float off = fq4_cpu::fp16_to_f32(wb[kb].off);
                for (int sb = 0; sb < 8; ++sb) {
                    const uint8_t* qs = wb[kb].qs + sb * 16;
                    for (int j = 0; j < 16; ++j) {
                        acc += double((float(qs[j] & 0xF) + off) * d) * x[kb * 256 + sb * 32 + j];
                        acc += double((float(qs[j] >> 4) + off) * d) * x[kb * 256 + sb * 32 + j + 16];
                    }
                }
            }
            ref_f32[static_cast<size_t>(t) * n_out + r] = static_cast<float>(acc);
        }
    }

    uint8_t* d_w = nullptr;
    uint8_t* d_xq = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_ws = nullptr, *d_xs = nullptr, *d_wd = nullptr, *d_wo8 = nullptr, *d_xsum = nullptr;
    int8_t *d_wi8 = nullptr, *d_xi8 = nullptr;
    int32_t* d_yi32 = nullptr;
    const size_t y_elems = static_cast<size_t>(T) * n_out;
    HCK(hipMalloc(&d_w, h_w.size() * sizeof(fq4_cpu::BlockFq4_256)));
    HCK(hipMalloc(&d_xq, h_xq.size() * sizeof(fq4_cpu::BlockQ8_1)));
    HCK(hipMalloc(&d_x, h_x.size() * 4));
    HCK(hipMalloc(&d_y, y_elems * 4));
    HCK(hipMalloc(&d_wi8, static_cast<size_t>(n_out) * n_in));
    HCK(hipMalloc(&d_xi8, static_cast<size_t>(T) * n_in));
    HCK(hipMalloc(&d_yi32, y_elems * 4));
    HCK(hipMalloc(&d_ws, static_cast<size_t>(n_out) * 4));
    HCK(hipMalloc(&d_xs, static_cast<size_t>(T) * n_kb * 4));
    HCK(hipMalloc(&d_wd, static_cast<size_t>(n_kb) * n_out * 4));
    HCK(hipMalloc(&d_wo8, static_cast<size_t>(n_kb) * n_out * 4));
    HCK(hipMalloc(&d_xsum, static_cast<size_t>(n_kb) * T * 4));
    HCK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(fq4_cpu::BlockFq4_256), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(fq4_cpu::BlockQ8_1), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));

    // Arm 2: Custom Wave32 sdot4
    sdot4_pf::launch_fq4_sdot4_gemm_f32(d_w, d_xq, d_y, n_in, n_out, T, nullptr);
    HCK(hipDeviceSynchronize());
    std::vector<float> got_sd(y_elems);
    HCK(hipMemcpy(got_sd.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
    const double e_sd_q8 = rel_l1(got_sd, ref_q8);
    const double e_sd_f32 = rel_l1(got_sd, ref_f32);

    double e_asm_q8 = -1.0, e_asm128x64_q8 = -1.0, e_asm128_q8 = -1.0;
    if (g_asm_fn) {
        HCK(hipMemset(d_y, 0, y_elems * 4));
        launch_asm_micro(d_w, d_xq, d_y, n_in, n_out, T);
        HCK(hipDeviceSynchronize());
        std::vector<float> got_asm(y_elems);
        HCK(hipMemcpy(got_asm.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
        e_asm_q8 = rel_l1(got_asm, ref_q8);
    }
    if (g_asm128x64_fn) {
        HCK(hipMemset(d_y, 0, y_elems * 4));
        launch_asm_tile(g_asm128x64_fn, 128, 64, d_w, d_xq, d_y, n_in, n_out, T);
        HCK(hipDeviceSynchronize());
        std::vector<float> got_asm128x64(y_elems);
        HCK(hipMemcpy(got_asm128x64.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
        e_asm128x64_q8 = rel_l1(got_asm128x64, ref_q8);
    }
    if (g_asm128_fn) {
        HCK(hipMemset(d_y, 0, y_elems * 4));
        launch_asm_tile(g_asm128_fn, 128, 128, d_w, d_xq, d_y, n_in, n_out, T);
        HCK(hipDeviceSynchronize());
        std::vector<float> got_asm128(y_elems);
        HCK(hipMemcpy(got_asm128.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
        e_asm128_q8 = rel_l1(got_asm128, ref_q8);
    }

    double e_i8r = 0.0, e_k256 = 0.0;
    if (run_i8) {
        // Arm 3: Tensile 4xi8I per-row
        hipLaunchKernelGGL(sdot4_pf::k_fq4_dequant_i8_perrow, dim3(n_out), dim3(256), 0, nullptr, d_w, d_wi8, d_ws, n_in, n_out);
        hipLaunchKernelGGL(sdot4_pf::k_quant_i8_perrow, dim3(T), dim3(256), 0, nullptr, d_x, d_xi8, d_xs, n_in, T);
        const int32_t alpha_i = 1, beta_i = 0;
        BCK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, n_out, T, n_in, &alpha_i,
                          d_wi8, HIP_R_8I, n_in, d_xi8, HIP_R_8I, n_in,
                          &beta_i, d_yi32, HIP_R_32I, n_out, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
        hipLaunchKernelGGL(sdot4_pf::k_i32_to_f32_rescale, dim3((y_elems + 255) / 256), dim3(256), 0, nullptr,
                           d_yi32, d_ws, d_xs, d_y, n_out, T);
        HCK(hipDeviceSynchronize());
        std::vector<float> got_i8r(y_elems);
        HCK(hipMemcpy(got_i8r.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
        e_i8r = rel_l1(got_i8r, ref_f32);

        // Arm 4: Tensile 4xi8I exact K_grp=256 (q - 8)
        const int64_t total_blk = static_cast<int64_t>(n_out) * n_kb;
        hipLaunchKernelGGL(sdot4_pf::k_fq4_unpack_i8_centered, dim3((total_blk + 7) / 8), dim3(256), 0, nullptr,
                           d_w, d_wi8, d_wd, d_wo8, n_in, n_out);
        hipLaunchKernelGGL(sdot4_pf::k_quant_i8_k256, dim3(n_kb, T), dim3(256), 0, nullptr,
                           d_x, d_xi8, d_xs, d_xsum, n_in, T);
        for (int kbx = 0; kbx < n_kb; ++kbx) {
            BCK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, n_out, T, 256, &alpha_i,
                              d_wi8 + static_cast<size_t>(kbx) * n_out * 256, HIP_R_8I, 256,
                              d_xi8 + static_cast<size_t>(kbx) * T * 256, HIP_R_8I, 256,
                              &beta_i, d_yi32, HIP_R_32I, n_out, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
            hipLaunchKernelGGL(sdot4_pf::k_i32_accum_k256_f32, dim3((y_elems + 255) / 256), dim3(256), 0, nullptr,
                               d_yi32, d_wd + static_cast<size_t>(kbx) * n_out, d_wo8 + static_cast<size_t>(kbx) * n_out,
                               d_xs + static_cast<size_t>(kbx) * T, d_xsum + static_cast<size_t>(kbx) * T,
                               d_y, n_out, T, kbx == 0);
        }
        HCK(hipDeviceSynchronize());
        std::vector<float> got_k256(y_elems);
        HCK(hipMemcpy(got_k256.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
        e_k256 = rel_l1(got_k256, ref_f32);
    }

    const bool asm_ok = (!g_asm_fn) || (e_asm_q8 < 1e-4);
    const bool asm128x64_ok = (!g_asm128x64_fn) || (e_asm128x64_q8 < 1e-4);
    const bool asm128_ok = (!g_asm128_fn) || (e_asm128_q8 < 1e-4);

    bool new_ok = true;
    double e_q8b64 = -1.0, e_q8b128 = -1.0, e_i4_64 = -1.0, e_i4_128 = -1.0;
    if (g_q8b_128x64_fn || g_q8b_128_fn) {
        std::vector<BlockQ8_256> h_xq8b(static_cast<size_t>(T) * n_kb);
        std::vector<float> ref_q8b(y_elems, 0.0f);
        for (int t = 0; t < T; ++t) {
            quantize_q8_256_row(h_x.data() + static_cast<size_t>(t) * n_in, h_xq8b.data() + static_cast<size_t>(t) * n_kb, n_in);
            for (int r = 0; r < n_out; ++r)
                ref_q8b[static_cast<size_t>(t) * n_out + r] = fq4_dot_q8_256_scalar(
                    h_w.data() + static_cast<size_t>(r) * n_kb, h_xq8b.data() + static_cast<size_t>(t) * n_kb, n_in);
        }
        uint8_t* d_xq8b = nullptr;
        HCK(hipMalloc(&d_xq8b, h_xq8b.size() * sizeof(BlockQ8_256)));
        HCK(hipMemcpy(d_xq8b, h_xq8b.data(), h_xq8b.size() * sizeof(BlockQ8_256), hipMemcpyHostToDevice));
        std::vector<float> got(y_elems);
        if (g_q8b_128x64_fn) {
            HCK(hipMemset(d_y, 0, y_elems * 4));
            launch_asm_tile(g_q8b_128x64_fn, 128, 64, d_w, d_xq8b, d_y, n_in, n_out, T);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(got.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
            e_q8b64 = rel_l1(got, ref_q8b);
            if (e_q8b64 >= 1e-4) new_ok = false;
        }
        if (g_q8b_128_fn) {
            HCK(hipMemset(d_y, 0, y_elems * 4));
            launch_asm_tile(g_q8b_128_fn, 128, 128, d_w, d_xq8b, d_y, n_in, n_out, T);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(got.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
            e_q8b128 = rel_l1(got, ref_q8b);
            if (e_q8b128 >= 1e-4) new_ok = false;
        }
        if (g_fq4_128t_fn) {
            HCK(hipMemset(d_y, 0, y_elems * 4));
            launch_asm_tile(g_fq4_128t_fn, 128, 64, d_w, d_xq8b, d_y, n_in, n_out, T, 128);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(got.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
            const double e_128t = rel_l1(got, ref_q8b);
            std::printf("  [fq4_128t %.2e]", e_128t);
            if (e_128t >= 1e-4) new_ok = false;
        }
        HCK(hipFree(d_xq8b));
    }
    if (g_i4_128x64_fn || g_i4_128_fn) {
        std::vector<BlockQ4_256> h_xq4b(static_cast<size_t>(T) * n_kb);
        std::vector<float> ref_q4b(y_elems, 0.0f);
        for (int t = 0; t < T; ++t) {
            quantize_q4_256_row(h_x.data() + static_cast<size_t>(t) * n_in, h_xq4b.data() + static_cast<size_t>(t) * n_kb, n_in);
            for (int r = 0; r < n_out; ++r)
                ref_q4b[static_cast<size_t>(t) * n_out + r] = fq4_dot_q4_256_scalar(
                    h_w.data() + static_cast<size_t>(r) * n_kb, h_xq4b.data() + static_cast<size_t>(t) * n_kb, n_in);
        }
        uint8_t* d_xq4b = nullptr;
        HCK(hipMalloc(&d_xq4b, h_xq4b.size() * sizeof(BlockQ4_256)));
        HCK(hipMemcpy(d_xq4b, h_xq4b.data(), h_xq4b.size() * sizeof(BlockQ4_256), hipMemcpyHostToDevice));
        std::vector<float> got(y_elems);
        if (g_i4_128x64_fn) {
            HCK(hipMemset(d_y, 0, y_elems * 4));
            launch_asm_tile(g_i4_128x64_fn, 128, 64, d_w, d_xq4b, d_y, n_in, n_out, T);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(got.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
            e_i4_64 = rel_l1(got, ref_q4b);
            if (e_i4_64 >= 1e-4) new_ok = false;
        }
        if (g_i4_128_fn) {
            HCK(hipMemset(d_y, 0, y_elems * 4));
            launch_asm_tile(g_i4_128_fn, 128, 128, d_w, d_xq4b, d_y, n_in, n_out, T);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(got.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
            e_i4_128 = rel_l1(got, ref_q4b);
            if (e_i4_128 >= 1e-4) new_ok = false;
        }
        if (g_i4_128t_fn) {
            HCK(hipMemset(d_y, 0, y_elems * 4));
            launch_asm_tile(g_i4_128t_fn, 128, 64, d_w, d_xq4b, d_y, n_in, n_out, T, 128);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(got.data(), d_y, y_elems * 4, hipMemcpyDeviceToHost));
            const double e_i4t = rel_l1(got, ref_q4b);
            std::printf("  [i4_128t %.2e]", e_i4t);
            if (e_i4t >= 1e-4) new_ok = false;
        }
        HCK(hipFree(d_xq4b));
    }

    const bool ok = (e_sd_q8 < 1e-4 && e_sd_f32 < 2e-2 && (!run_i8 || (e_k256 < 2e-2 && e_i8r < 5e-2)) && asm_ok && asm128x64_ok && asm128_ok && new_ok);
    std::printf("parity (%4dx%-4d) T=%3d | sdot4=%.2e", n_in, n_out, T, e_sd_q8);
    if (g_asm_fn) std::printf(" | a64=%.2e", e_asm_q8);
    if (g_asm128x64_fn) std::printf(" | a128x64=%.2e", e_asm128x64_q8);
    if (g_asm128_fn) std::printf(" | a128=%.2e", e_asm128_q8);
    if (g_q8b_128x64_fn) std::printf(" | q8b64=%.2e", e_q8b64);
    if (g_q8b_128_fn) std::printf(" | q8b128=%.2e", e_q8b128);
    if (g_i4_128x64_fn) std::printf(" | i4_64=%.2e", e_i4_64);
    if (g_i4_128_fn) std::printf(" | i4_128=%.2e", e_i4_128);
    if (run_i8) std::printf(" | i8_k256=%.2e | i8_row=%.2e", e_k256, e_i8r);
    std::printf(" %s\n", ok ? "PASS" : "FAIL");

    HCK(hipFree(d_w)); HCK(hipFree(d_xq)); HCK(hipFree(d_x)); HCK(hipFree(d_y));
    HCK(hipFree(d_wi8)); HCK(hipFree(d_xi8)); HCK(hipFree(d_yi32));
    HCK(hipFree(d_ws)); HCK(hipFree(d_xs)); HCK(hipFree(d_wd)); HCK(hipFree(d_wo8)); HCK(hipFree(d_xsum));
    return ok ? 0 : 1;
}

void run_accuracy_probe(std::mt19937& rng) {
    const int K = 2048, N = 512, T = 16;
    const int n_kb = K >> 8;
    const int n_q8 = K >> 5;
    std::vector<fq4_cpu::BlockFq4_256> h_w;
    fill_fq4(rng, K, N, h_w);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint8_t> is_out(K, 0);
    std::uniform_int_distribution<int> cd(0, K - 1);
    for (int placed = 0; placed < 20; ) {
        int c = cd(rng);
        if (!is_out[c]) { is_out[c] = 1; ++placed; }
    }
    auto probe_case = [&](const char* label, bool with_outliers) {
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < K; ++c) {
                h_x[static_cast<size_t>(t) * K + c] = nd(rng) * (with_outliers && is_out[c] ? 15.0f : 1.0f);
            }
        }
        std::vector<float> h_x_no_out = h_x;
        if (with_outliers) {
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < K; ++c)
                    if (is_out[c]) h_x_no_out[static_cast<size_t>(t) * K + c] = 0.0f;
        }
        std::vector<float> ref(T * N, 0.0f), y_q8_1(T * N), y_q8_256(T * N), y_q4(T * N), y_q4_split(T * N);
        std::vector<fq4_cpu::BlockQ8_1> xq8_1(n_q8);
        std::vector<BlockQ8_256> xq8b(n_kb);
        std::vector<BlockQ4_256> xq4b(n_kb), xq4s(n_kb);
        for (int t = 0; t < T; ++t) {
            const float* xp = h_x.data() + static_cast<size_t>(t) * K;
            const float* xs = h_x_no_out.data() + static_cast<size_t>(t) * K;
            fq4_cpu::quantize_q8_1_row(xp, xq8_1.data(), K);
            quantize_q8_256_row(xp, xq8b.data(), K);
            quantize_q4_256_row(xp, xq4b.data(), K);
            quantize_q4_256_row(xs, xq4s.data(), K);
            for (int r = 0; r < N; ++r) {
                const auto* wb = h_w.data() + static_cast<size_t>(r) * n_kb;
                double acc_all = 0.0, acc_out = 0.0;
                for (int kb = 0; kb < n_kb; ++kb) {
                    const float dw = fq4_cpu::fp16_to_f32(wb[kb].d);
                    const float off = fq4_cpu::fp16_to_f32(wb[kb].off);
                    for (int sb = 0; sb < 8; ++sb) {
                        const uint8_t* qs = wb[kb].qs + sb * 16;
                        for (int j = 0; j < 16; ++j) {
                            const int c0 = kb * 256 + sb * 32 + j;
                            const int c1 = c0 + 16;
                            const double t0 = double((float(qs[j] & 0xF) + off) * dw) * xp[c0];
                            const double t1 = double((float(qs[j] >> 4) + off) * dw) * xp[c1];
                            acc_all += t0 + t1;
                            if (with_outliers) {
                                if (is_out[c0]) acc_out += t0;
                                if (is_out[c1]) acc_out += t1;
                            }
                        }
                    }
                }
                const int idx = t * N + r;
                ref[idx] = static_cast<float>(acc_all);
                y_q8_1[idx] = fq4_cpu::fq4_dot_q8_1_scalar(wb, xq8_1.data(), K);
                y_q8_256[idx] = fq4_dot_q8_256_scalar(wb, xq8b.data(), K);
                y_q4[idx] = fq4_dot_q4_256_scalar(wb, xq4b.data(), K);
                y_q4_split[idx] = fq4_dot_q4_256_scalar(wb, xq4s.data(), K) + static_cast<float>(acc_out);
            }
        }
        std::printf("accuracy %-14s vs FP32 | Q8_1(K=32)=%.3e | Q8_256=%.3e | Q4_256=%.3e | Q4_256+1%%out=%.3e\n",
                    label, rel_l1(y_q8_1, ref), rel_l1(y_q8_256, ref), rel_l1(y_q4, ref), rel_l1(y_q4_split, ref));
    };
    probe_case("gaussian", false);
    probe_case("1%_15x_outlier", true);
}

void run_bench(hipblasHandle_t h, rocblas_handle rb, const Shape& sh, int iters, std::mt19937& rng) {
    const int K = sh.n_in, N = sh.n_out, T = sh.T;
    const int n_kb = K >> 8;
    const int n_q8 = K >> 5;
    std::vector<fq4_cpu::BlockFq4_256> h_w;
    fill_fq4(rng, K, N, h_w);

    uint8_t *d_w = nullptr, *d_xq = nullptr;
    __half *d_wf16 = nullptr, *d_xf16 = nullptr, *d_yf16 = nullptr;
    int8_t *d_wi8 = nullptr, *d_xi8 = nullptr;
    int32_t* d_yi32 = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_ws = nullptr, *d_xs = nullptr, *d_wd = nullptr, *d_wo8 = nullptr, *d_xsum = nullptr;

    const size_t y_elems = static_cast<size_t>(T) * N;
    HCK(hipMalloc(&d_w, h_w.size() * sizeof(fq4_cpu::BlockFq4_256)));
    HCK(hipMalloc(&d_xq, static_cast<size_t>(T) * n_q8 * sizeof(fq4_cpu::BlockQ8_1)));
    HCK(hipMalloc(&d_wf16, static_cast<size_t>(N) * K * 2));
    HCK(hipMalloc(&d_xf16, static_cast<size_t>(T) * K * 2));
    HCK(hipMalloc(&d_yf16, y_elems * 2));
    if (g_with_i8) {
        HCK(hipMalloc(&d_wi8, static_cast<size_t>(N) * K));
        HCK(hipMalloc(&d_xi8, static_cast<size_t>(T) * K));
        HCK(hipMalloc(&d_yi32, y_elems * 4));
        HCK(hipMalloc(&d_ws, static_cast<size_t>(N) * 4));
        HCK(hipMalloc(&d_xs, static_cast<size_t>(T) * n_kb * 4));
        HCK(hipMalloc(&d_wd, static_cast<size_t>(n_kb) * N * 4));
        HCK(hipMalloc(&d_wo8, static_cast<size_t>(n_kb) * N * 4));
        HCK(hipMalloc(&d_xsum, static_cast<size_t>(n_kb) * T * 4));
    }
    HCK(hipMalloc(&d_x, static_cast<size_t>(T) * K * 4));
    HCK(hipMalloc(&d_y, y_elems * 4));
    HCK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(fq4_cpu::BlockFq4_256), hipMemcpyHostToDevice));
    HCK(hipMemset(d_xq, 1, static_cast<size_t>(T) * n_q8 * sizeof(fq4_cpu::BlockQ8_1)));
    HCK(hipMemset(d_x, 0, static_cast<size_t>(T) * K * 4));
    HCK(hipMemset(d_wf16, 0, static_cast<size_t>(N) * K * 2));
    HCK(hipMemset(d_xf16, 0, static_cast<size_t>(T) * K * 2));

    hipEvent_t e0, e1;
    HCK(hipEventCreate(&e0)); HCK(hipEventCreate(&e1));
    auto time_fn = [&](auto fn) -> float {
        for (int i = 0; i < 3; ++i) fn();
        HCK(hipDeviceSynchronize());
        HCK(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) fn();
        HCK(hipEventRecord(e1));
        HCK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HCK(hipEventElapsedTime(&ms, e0, e1));
        return ms / static_cast<float>(iters);
    };

    const float af = 1.0f, bf = 0.0f;
    const int sol = tuned_hhs_solution(N, K, T);
    auto run_tuned_hhs = [&] {
        if (sol != 0) {
            RBCK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                 N, T, K, &af,
                                 d_wf16, rocblas_datatype_f16_r, K,
                                 d_xf16, rocblas_datatype_f16_r, K,
                                 &bf, d_yf16, rocblas_datatype_f16_r, N,
                                 d_yf16, rocblas_datatype_f16_r, N,
                                 rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, 0));
        } else {
            RBCK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                 N, T, K, &af,
                                 d_wf16, rocblas_datatype_f16_r, K,
                                 d_xf16, rocblas_datatype_f16_r, K,
                                 &bf, d_yf16, rocblas_datatype_f16_r, N,
                                 d_yf16, rocblas_datatype_f16_r, N,
                                 rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        }
    };

    const float ms_f16t_gemm = time_fn(run_tuned_hhs);
    const float ms_f16t_tot = time_fn([&] {
        hipLaunchKernelGGL(k_f32_to_f16_b, dim3((int64_t(T) * K + 255) / 256), dim3(256), 0, nullptr, d_x, d_xf16, int64_t(T) * K);
        fq4::launch_fq4_dequant_f16(d_w, d_wf16, N, K, nullptr);
        run_tuned_hhs();
    });

    float ms_sd_only = 0.0f;
    if (g_with_cpp) {
        ms_sd_only = time_fn([&] { sdot4_pf::launch_fq4_sdot4_gemm_f32(d_w, d_xq, d_y, K, N, T, nullptr); });
    }

    auto time_tile = [&](hipFunction_t fn, int bm, int bn, float& k_ms, float& e_ms) {
        if (!fn) { k_ms = 0.0f; e_ms = 0.0f; return; }
        k_ms = time_fn([&] { launch_asm_tile(fn, bm, bn, d_w, d_xq, d_y, K, N, T); });
        e_ms = time_fn([&] {
            hipLaunchKernelGGL(k_quant_q8_1_all, dim3(n_q8, T), dim3(32), 0, nullptr,
                               d_x, reinterpret_cast<fq4::Fq4Q8_1*>(d_xq), n_q8);
            launch_asm_tile(fn, bm, bn, d_w, d_xq, d_y, K, N, T);
        });
    };

    float ms_o64 = 0, ms_o64e = 0, ms_a64 = 0, ms_a64e = 0;
    float ms_a128x64 = 0, ms_a128x64e = 0, ms_o128 = 0, ms_o128e = 0, ms_a128 = 0, ms_a128e = 0;
    time_tile(g_asm_old64_fn,  64,  64, ms_o64,     ms_o64e);
    time_tile(g_asm_fn,        64,  64, ms_a64,     ms_a64e);
    time_tile(g_asm128x64_fn, 128,  64, ms_a128x64, ms_a128x64e);
    time_tile(g_asm_old128_fn,128, 128, ms_o128,    ms_o128e);
    time_tile(g_asm128_fn,    128, 128, ms_a128,    ms_a128e);

    float ms_q8b64 = 0, ms_q8b64e = 0, ms_q8b128 = 0, ms_q8b128e = 0, ms_fq4_128t = 0, ms_fq4_128te = 0;
    if (g_q8b_128x64_fn || g_q8b_128_fn || g_fq4_128t_fn) {
        uint8_t* d_xq8b = nullptr;
        HCK(hipMalloc(&d_xq8b, static_cast<size_t>(T) * n_kb * sizeof(BlockQ8_256)));
        HCK(hipMemset(d_xq8b, 1, static_cast<size_t>(T) * n_kb * sizeof(BlockQ8_256)));
        if (g_q8b_128x64_fn) {
            ms_q8b64 = time_fn([&] { launch_asm_tile(g_q8b_128x64_fn, 128, 64, d_w, d_xq8b, d_y, K, N, T); });
            ms_q8b64e = time_fn([&] {
                hipLaunchKernelGGL(k_quant_q8_256, dim3(n_kb, T), dim3(32), 0, nullptr, d_x, reinterpret_cast<BlockQ8_256*>(d_xq8b), n_kb);
                launch_asm_tile(g_q8b_128x64_fn, 128, 64, d_w, d_xq8b, d_y, K, N, T);
            });
        }
        if (g_q8b_128_fn) {
            ms_q8b128 = time_fn([&] { launch_asm_tile(g_q8b_128_fn, 128, 128, d_w, d_xq8b, d_y, K, N, T); });
            ms_q8b128e = time_fn([&] {
                hipLaunchKernelGGL(k_quant_q8_256, dim3(n_kb, T), dim3(32), 0, nullptr, d_x, reinterpret_cast<BlockQ8_256*>(d_xq8b), n_kb);
                launch_asm_tile(g_q8b_128_fn, 128, 128, d_w, d_xq8b, d_y, K, N, T);
            });
        }
        if (g_fq4_128t_fn) {
            ms_fq4_128t = time_fn([&] { launch_asm_tile(g_fq4_128t_fn, 128, 64, d_w, d_xq8b, d_y, K, N, T, 128); });
            ms_fq4_128te = time_fn([&] {
                hipLaunchKernelGGL(k_quant_q8_256, dim3(n_kb, T), dim3(32), 0, nullptr, d_x, reinterpret_cast<BlockQ8_256*>(d_xq8b), n_kb);
                launch_asm_tile(g_fq4_128t_fn, 128, 64, d_w, d_xq8b, d_y, K, N, T, 128);
            });
        }
        HCK(hipFree(d_xq8b));
    }
    float ms_i4_64 = 0, ms_i4_64e = 0, ms_i4_128 = 0, ms_i4_128e = 0, ms_i4_128t = 0, ms_i4_128te = 0;
    if (g_i4_128x64_fn || g_i4_128_fn || g_i4_128t_fn) {
        uint8_t* d_xq4b = nullptr;
        HCK(hipMalloc(&d_xq4b, static_cast<size_t>(T) * n_kb * sizeof(BlockQ4_256)));
        HCK(hipMemset(d_xq4b, 1, static_cast<size_t>(T) * n_kb * sizeof(BlockQ4_256)));
        if (g_i4_128x64_fn) {
            ms_i4_64 = time_fn([&] { launch_asm_tile(g_i4_128x64_fn, 128, 64, d_w, d_xq4b, d_y, K, N, T); });
            ms_i4_64e = time_fn([&] {
                hipLaunchKernelGGL(k_quant_q4_256, dim3(n_kb, T), dim3(32), 0, nullptr, d_x, reinterpret_cast<BlockQ4_256*>(d_xq4b), n_kb);
                launch_asm_tile(g_i4_128x64_fn, 128, 64, d_w, d_xq4b, d_y, K, N, T);
            });
        }
        if (g_i4_128_fn) {
            ms_i4_128 = time_fn([&] { launch_asm_tile(g_i4_128_fn, 128, 128, d_w, d_xq4b, d_y, K, N, T); });
            ms_i4_128e = time_fn([&] {
                hipLaunchKernelGGL(k_quant_q4_256, dim3(n_kb, T), dim3(32), 0, nullptr, d_x, reinterpret_cast<BlockQ4_256*>(d_xq4b), n_kb);
                launch_asm_tile(g_i4_128_fn, 128, 128, d_w, d_xq4b, d_y, K, N, T);
            });
        }
        if (g_i4_128t_fn) {
            ms_i4_128t = time_fn([&] { launch_asm_tile(g_i4_128t_fn, 128, 64, d_w, d_xq4b, d_y, K, N, T, 128); });
            ms_i4_128te = time_fn([&] {
                hipLaunchKernelGGL(k_quant_q4_256, dim3(n_kb, T), dim3(32), 0, nullptr, d_x, reinterpret_cast<BlockQ4_256*>(d_xq4b), n_kb);
                launch_asm_tile(g_i4_128t_fn, 128, 64, d_w, d_xq4b, d_y, K, N, T, 128);
            });
        }
        HCK(hipFree(d_xq4b));
    }
    float ms_w8_32 = 0, ms_w8_32t = 0, ms_w8_64 = 0, ms_w8_64t = 0;
    float ms_w8_128 = 0, ms_w8_128t = 0, ms_w8_128q = 0;
    float ms_w8_256 = 0, ms_w8_256t = 0, ms_w8_256q = 0;
    if (g_with_w8) {
        const int64_t ldk = strata::kernels::rdna2_w8_padded_ldk(K);
        int8_t *d_wi8p = nullptr, *d_xi8p = nullptr;
        float *d_wdp = nullptr, *d_xdp = nullptr;
        HCK(hipMalloc(&d_wi8p, (size_t)N * ldk));
        HCK(hipMalloc(&d_xi8p, (size_t)T * ldk));
        HCK(hipMalloc(&d_wdp, (size_t)N * (K / 32) * 4));
        HCK(hipMalloc(&d_xdp, (size_t)T * (K / 32) * 4));
        HCK(hipMemset(d_wi8p, 1, (size_t)N * ldk));
        HCK(hipMemset(d_xi8p, 1, (size_t)T * ldk));
        HCK(hipMemset(d_wdp, 0, (size_t)N * (K / 32) * 4));
        HCK(hipMemset(d_xdp, 0, (size_t)T * (K / 32) * 4));
        ms_w8_32   = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 32,  nullptr, ldk, 0); });
        ms_w8_32t  = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 32,  nullptr, ldk, 1); });
        ms_w8_64   = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 64,  nullptr, ldk, 0); });
        ms_w8_64t  = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 64,  nullptr, ldk, 1); });
        ms_w8_128  = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 128, nullptr, ldk, 0); });
        ms_w8_128t = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 128, nullptr, ldk, 1); });
        ms_w8_128q = time_fn([&] {
            strata::kernels::rdna2_quant_f16_to_w8(reinterpret_cast<const uint16_t*>(d_xf16), d_xi8p, d_xdp, T, K, 128, nullptr, ldk);
            strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 128, nullptr, ldk, 0);
        });
        ms_w8_256  = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 256, nullptr, ldk, 0); });
        ms_w8_256t = time_fn([&] { strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 256, nullptr, ldk, 1); });
        ms_w8_256q = time_fn([&] {
            strata::kernels::rdna2_quant_f16_to_w8(reinterpret_cast<const uint16_t*>(d_xf16), d_xi8p, d_xdp, T, K, 256, nullptr, ldk);
            strata::kernels::rdna2_launch_w8_sdot4_gemm(d_wi8p, d_wdp, d_xi8p, d_xdp, d_y, K, N, T, N, 256, nullptr, ldk, 0);
        });
        HCK(hipFree(d_wi8p)); HCK(hipFree(d_xi8p)); HCK(hipFree(d_wdp)); HCK(hipFree(d_xdp));
    }

    const double gops = 2.0 * double(N) * double(T) * double(K) / 1e12;
    auto pcell = [&](const char* lbl, float ms) {
        std::printf(" | %s=%5.2fms(%5.1fT)", lbl, ms, ms > 0 ? gops / (ms * 1e-3) : 0.0);
    };
    std::printf("%-9s %5dx%-5d T=%4d%s", sh.name, K, N, T, sol ? "*" : " ");
    pcell("hhsG", ms_f16t_gemm);
    pcell("hhsE", ms_f16t_tot);
    if (g_with_cpp) pcell("cpp", ms_sd_only);
    if (g_asm_old64_fn) pcell("o64", ms_o64);
    if (g_asm_fn)       pcell("a64", ms_a64);
    if (g_asm128x64_fn) { pcell("q8_1", ms_a128x64); pcell("E", ms_a128x64e); }
    if (g_asm_old128_fn) pcell("o128", ms_o128);
    if (g_asm128_fn)    { pcell("a128", ms_a128); pcell("E", ms_a128e); }
    if (g_q8b_128x64_fn){ pcell("q8b64", ms_q8b64); pcell("E", ms_q8b64e); }
    if (g_q8b_128_fn)   { pcell("q8b128", ms_q8b128); pcell("E", ms_q8b128e); }
    if (g_fq4_128t_fn)  { pcell("fq4_128t", ms_fq4_128t); pcell("E", ms_fq4_128te); }
    if (g_i4_128x64_fn) { pcell("i4_64", ms_i4_64); pcell("E", ms_i4_64e); }
    if (g_i4_128_fn)    { pcell("i4_128", ms_i4_128); pcell("E", ms_i4_128e); }
    if (g_i4_128t_fn)   { pcell("i4_128t", ms_i4_128t); pcell("E", ms_i4_128te); }
    if (g_with_w8)      { pcell("w8p64", ms_w8_64); pcell("w8p128", ms_w8_128); pcell("q", ms_w8_128q); pcell("w8p256", ms_w8_256); pcell("q", ms_w8_256q); pcell("w8p32", ms_w8_32); pcell("t32", ms_w8_32t); pcell("t64", ms_w8_64t); pcell("t128", ms_w8_128t); pcell("t256", ms_w8_256t); }

    if (g_with_i8) {
        const int32_t ai = 1, bi = 0;
        const int64_t total_blk = static_cast<int64_t>(N) * n_kb;
        const float ms_i8r_gemm = time_fn([&] {
            BCK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &ai,
                              d_wi8, HIP_R_8I, K, d_xi8, HIP_R_8I, K,
                              &bi, d_yi32, HIP_R_32I, N, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
        });
        const float ms_k256 = time_fn([&] {
            hipLaunchKernelGGL(sdot4_pf::k_fq4_unpack_i8_centered, dim3((total_blk + 7) / 8), dim3(256), 0, nullptr,
                               d_w, d_wi8, d_wd, d_wo8, K, N);
            hipLaunchKernelGGL(sdot4_pf::k_quant_i8_k256, dim3(n_kb, T), dim3(256), 0, nullptr,
                               d_x, d_xi8, d_xs, d_xsum, K, T);
            for (int kbx = 0; kbx < n_kb; ++kbx) {
                BCK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, 256, &ai,
                                  d_wi8 + static_cast<size_t>(kbx) * N * 256, HIP_R_8I, 256,
                                  d_xi8 + static_cast<size_t>(kbx) * T * 256, HIP_R_8I, 256,
                                  &bi, d_yi32, HIP_R_32I, N, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
                hipLaunchKernelGGL(sdot4_pf::k_i32_accum_k256_f32, dim3((y_elems + 255) / 256), dim3(256), 0, nullptr,
                                   d_yi32, d_wd + static_cast<size_t>(kbx) * N, d_wo8 + static_cast<size_t>(kbx) * N,
                                   d_xs + static_cast<size_t>(kbx) * T, d_xsum + static_cast<size_t>(kbx) * T,
                                   d_y, N, T, kbx == 0);
            }
        });
        pcell("i8g", ms_i8r_gemm);
        pcell("k256", ms_k256);
    }
    std::printf("\n");

    HCK(hipEventDestroy(e0)); HCK(hipEventDestroy(e1));
    HCK(hipFree(d_w)); HCK(hipFree(d_xq)); HCK(hipFree(d_wf16)); HCK(hipFree(d_xf16)); HCK(hipFree(d_yf16));
    HCK(hipFree(d_x)); HCK(hipFree(d_y));
    if (g_with_i8) {
        HCK(hipFree(d_wi8)); HCK(hipFree(d_xi8)); HCK(hipFree(d_yi32));
        HCK(hipFree(d_ws)); HCK(hipFree(d_xs)); HCK(hipFree(d_wd)); HCK(hipFree(d_wo8)); HCK(hipFree(d_xsum));
    }
}

} // namespace

int run_gguf_sdot4_parity(int ty, const char* name, int n_in, int n_out, int T, std::mt19937& rng) {
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    int bsz = (ty == 12) ? 144 : (ty == 13) ? 176 : (ty == 18) ? 98 : (ty == 21) ? 110 : 82;
    std::vector<uint8_t> h_w(static_cast<size_t>(n_out) * n_kb * bsz);
    std::uniform_int_distribution<int> bd(0, 255);
    for (auto& b : h_w) b = static_cast<uint8_t>(bd(rng));
    // Clamp FP16 d/dm headers to small finite positive values so random bytes don't produce NaN/Inf
    for (int r = 0; r < n_out; ++r) {
        for (int kb = 0; kb < n_kb; ++kb) {
            uint8_t* bp = h_w.data() + (static_cast<size_t>(r) * n_kb + kb) * bsz;
            uint16_t d = fq4_cpu::f32_to_fp16_rn(0.01f);
            std::memcpy(bp, &d, 2);
            if (ty == 12 || ty == 13) {
                uint16_t dm = fq4_cpu::f32_to_fp16_rn(0.005f);
                std::memcpy(bp + 2, &dm, 2);
            }
        }
    }
    std::vector<float> h_x(static_cast<size_t>(T) * n_in);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : h_x) v = nd(rng);
    std::vector<fq4_cpu::BlockQ8_1> h_xq(static_cast<size_t>(T) * n_q8);
    for (int t = 0; t < T; ++t) {
        fq4_cpu::quantize_q8_1_row(h_x.data() + static_cast<size_t>(t) * n_in,
                                   h_xq.data() + static_cast<size_t>(t) * n_q8, n_in);
    }

    uint8_t *d_w = nullptr, *d_xq = nullptr;
    float *d_y_pf = nullptr, *d_y_ref = nullptr;
    const size_t y_elems = static_cast<size_t>(T) * n_out;
    HCK(hipMalloc(&d_w, h_w.size()));
    HCK(hipMalloc(&d_xq, h_xq.size() * sizeof(fq4_cpu::BlockQ8_1)));
    HCK(hipMalloc(&d_y_pf, y_elems * 4));
    HCK(hipMalloc(&d_y_ref, y_elems * 4));
    HCK(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(fq4_cpu::BlockQ8_1), hipMemcpyHostToDevice));

    if (!sdot4_pf::launch_sdot4_gemm_f32(ty, d_w, d_xq, d_y_pf, n_in, n_out, T, nullptr)) return 1;
    // Reference via expdec::launch_dense_expdec_mmvq on 16-token slices (exact same Q8_1 arithmetic!)
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nt = std::min(16, T - t0);
        if (!expdec::launch_dense_expdec_mmvq(
                ty, d_w,
                d_xq + static_cast<size_t>(t0) * n_q8 * sizeof(fq4_cpu::BlockQ8_1),
                d_y_ref + static_cast<size_t>(t0) * n_out, n_in, n_out, nt, nullptr)) return 1;
    }
    HCK(hipDeviceSynchronize());
    std::vector<float> got(y_elems), ref(y_elems);
    HCK(hipMemcpy(got.data(), d_y_pf, y_elems * 4, hipMemcpyDeviceToHost));
    HCK(hipMemcpy(ref.data(), d_y_ref, y_elems * 4, hipMemcpyDeviceToHost));
    const double err = rel_l1(got, ref);
    const bool ok = (err < 1e-4);
    std::printf("parity %-8s (%4dx%-4d) T=%3d | sdot4_vs_expdec=%.2e %s\n", name, n_in, n_out, T, err, ok ? "PASS" : "FAIL");
    HCK(hipFree(d_w)); HCK(hipFree(d_xq)); HCK(hipFree(d_y_pf)); HCK(hipFree(d_y_ref));
    return ok ? 0 : 1;
}

int run_w8_multiformat_check(rocblas_handle rb, int ty, const char* name, int K, int N, int T,
                             int kblock, bool time_it, int iters, std::mt19937& rng) {
    const int64_t rb_bytes = (ty == 8) ? (K / 32) * 34 :
                             (ty == 12) ? (K / 256) * 144 :
                             (ty == 13) ? (K / 256) * 176 :
                             (ty == 14) ? (K / 256) * 210 : (K / 256) * 136;
    const int blk_elems = (ty == 8) ? 32 : 256;
    const int bsz = (ty == 8) ? 34 : (ty == 12) ? 144 : (ty == 13) ? 176 : (ty == 14) ? 210 : 136;
    std::vector<uint8_t> h_w(static_cast<size_t>(N) * rb_bytes);
    std::uniform_int_distribution<int> bd(0, 255);
    for (auto& b : h_w) b = static_cast<uint8_t>(bd(rng));
    // Clamp FP16 scales to realistic finite ranges so random bytes don't produce NaN/Inf
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / blk_elems; ++b) {
            uint8_t* bp = h_w.data() + static_cast<size_t>(r) * rb_bytes + static_cast<size_t>(b) * bsz;
            uint16_t d = fq4_cpu::f32_to_fp16_rn(0.01f);
            if (ty == 14) {
                std::memcpy(bp + 208, &d, 2);
            } else {
                std::memcpy(bp, &d, 2);
                if (ty == 12 || ty == 13) {
                    uint16_t dm = fq4_cpu::f32_to_fp16_rn(0.005f);
                    std::memcpy(bp + 2, &dm, 2);
                }
            }
        }
    }
    std::vector<float> h_x(static_cast<size_t>(T) * K);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : h_x) v = nd(rng);
    std::vector<uint16_t> h_xf16(h_x.size());
    for (size_t i = 0; i < h_x.size(); ++i) h_xf16[i] = fq4_cpu::f32_to_fp16_rn(h_x[i]);

    uint8_t* d_w = nullptr;
    uint16_t *d_xf16 = nullptr, *d_wf16 = nullptr, *d_yf16 = nullptr;
    float *d_wf32 = nullptr, *d_y = nullptr;
    void* d_scratch = nullptr;
    void* d_xq = nullptr;
    size_t d_xq_bytes = 0;
    const int64_t ldk = strata::kernels::rdna2_w8_padded_ldk(K);
    const size_t sc_bytes = strata::kernels::rdna2_sdot4_dense_direct(ty)
        ? static_cast<size_t>(N) * ldk + static_cast<size_t>(N) * (K / 32) * 4 + 1024
        : static_cast<size_t>(N) * K * 2 + 1024;
    HCK(hipMalloc(&d_w, h_w.size()));
    HCK(hipMalloc(&d_xf16, h_xf16.size() * 2));
    HCK(hipMalloc(&d_y, static_cast<size_t>(T) * N * 4));
    HCK(hipMalloc(&d_scratch, sc_bytes));
    HCK(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_xf16, h_xf16.data(), h_xf16.size() * 2, hipMemcpyHostToDevice));

    // Parity check vs exact dequant_f32 + CPU FP64 dot product
    bool ok = true;
    double err = 0.0;
    if (!time_it) {
        HCK(hipMalloc(&d_wf32, static_cast<size_t>(N) * K * 4));
        strata::kernels::dequant_f32(ty, d_w, 0, N, K, d_wf32, nullptr);
        std::vector<float> h_wf32(static_cast<size_t>(N) * K);
        HCK(hipMemcpy(h_wf32.data(), d_wf32, h_wf32.size() * 4, hipMemcpyDeviceToHost));
        HCK(hipFree(d_wf32));
        HCK(hipMemset(d_y, 0, static_cast<size_t>(T) * N * 4));
        if (!strata::kernels::rdna2_sdot4_dense_gemm(ty, d_xf16, d_w, d_y, T, N, K, N,
                                                    d_scratch, sc_bytes, d_xq, d_xq_bytes, kblock, nullptr, 0)) {
            std::printf("w8_parity %-7s K=%d FAIL (128x128 launch returned false)\n", name, kblock);
            ok = false;
        } else {
            HCK(hipDeviceSynchronize());
            std::vector<float> got(static_cast<size_t>(T) * N), got_t(static_cast<size_t>(T) * N), ref(static_cast<size_t>(T) * N);
            HCK(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
            HCK(hipMemset(d_y, 0, static_cast<size_t>(T) * N * 4));
            const bool okt = strata::kernels::rdna2_sdot4_dense_gemm(ty, d_xf16, d_w, d_y, T, N, K, N,
                                                                     d_scratch, sc_bytes, d_xq, d_xq_bytes, kblock, nullptr, 1);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(got_t.data(), d_y, got_t.size() * 4, hipMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += double(h_wf32[(size_t)r * K + k]) * double(h_x[(size_t)t * K + k]);
                    ref[(size_t)t * N + r] = static_cast<float>(acc);
                }
            }
            err = rel_l1(got, ref);
            const double err_t = okt ? rel_l1(got_t, got) : 9.9;
            ok = okt && (err < 3e-2) && (err_t < 1e-6);
            std::printf("w8_parity %-7s (%4dx%-4d) T=%3d K=%d | rel_l1_vs_f32=%.3e | 128t_vs_128=%.2e %s\n",
                        name, K, N, T, kblock, err, err_t, ok ? "PASS" : "FAIL");
        }
    } else {
        HCK(hipMalloc(&d_wf16, static_cast<size_t>(N) * K * 2));
        HCK(hipMalloc(&d_yf16, static_cast<size_t>(T) * N * 2));
        hipEvent_t e0, e1;
        HCK(hipEventCreate(&e0)); HCK(hipEventCreate(&e1));
        auto time_fn = [&](auto fn) -> float {
            for (int i = 0; i < 3; ++i) fn();
            HCK(hipDeviceSynchronize());
            HCK(hipEventRecord(e0));
            for (int i = 0; i < iters; ++i) fn();
            HCK(hipEventRecord(e1));
            HCK(hipEventSynchronize(e1));
            float ms = 0.0f;
            HCK(hipEventElapsedTime(&ms, e0, e1));
            return ms / static_cast<float>(iters);
        };
        const float af = 1.0f, bf = 0.0f;
        const int sol = tuned_hhs_solution(N, K, T);
        const float ms_hhs = time_fn([&] {
            strata::kernels::dequant_f16(ty, d_w, 0, N, K, d_wf16, nullptr);
            if (sol != 0) {
                RBCK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                     N, T, K, &af, d_wf16, rocblas_datatype_f16_r, K,
                                     d_xf16, rocblas_datatype_f16_r, K, &bf,
                                     d_yf16, rocblas_datatype_f16_r, N, d_yf16, rocblas_datatype_f16_r, N,
                                     rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, 0));
            } else {
                RBCK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                     N, T, K, &af, d_wf16, rocblas_datatype_f16_r, K,
                                     d_xf16, rocblas_datatype_f16_r, K, &bf,
                                     d_yf16, rocblas_datatype_f16_r, N, d_yf16, rocblas_datatype_f16_r, N,
                                     rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            }
        });
        const float ms_w8 = time_fn([&] {
            strata::kernels::rdna2_sdot4_dense_gemm(ty, d_xf16, d_w, d_y, T, N, K, N,
                                                    d_scratch, sc_bytes, d_xq, d_xq_bytes, kblock, nullptr);
        });
        const double gops = 2.0 * double(N) * double(T) * double(K) / 1e12;
        std::printf("w8_e2e %-7s %4dx%-4d T=%4d K=%d | hhsE=%5.2fms(%5.1fT) | w8E=%5.2fms(%5.1fT) | gain=%.2fx\n",
                    name, K, N, T, kblock,
                    ms_hhs, gops / (ms_hhs * 1e-3),
                    ms_w8, gops / (ms_w8 * 1e-3),
                    ms_hhs / ms_w8);
        HCK(hipEventDestroy(e0)); HCK(hipEventDestroy(e1));
        HCK(hipFree(d_wf16)); HCK(hipFree(d_yf16));
    }

    if (d_xq) HCK(hipFree(d_xq));
    HCK(hipFree(d_w)); HCK(hipFree(d_xf16)); HCK(hipFree(d_y)); HCK(hipFree(d_scratch));
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    bool parity_only = false;
    int iters = 15;
    const char* hsaco_path = nullptr;
    const char* hsaco128x64_path = nullptr;
    const char* hsaco128_path = nullptr;
    const char* hsaco_old64_path = nullptr;
    const char* hsaco_old128_path = nullptr;
    const char* hsaco_q8_128x64_path = nullptr;
    const char* hsaco_q8_128_path = nullptr;
    const char* hsaco_i4_128x64_path = nullptr;
    const char* hsaco_i4_128_path = nullptr;
    const char* hsaco_fq4_128t_path = nullptr;
    const char* hsaco_i4_128t_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (std::strcmp(argv[i], "--with-i8") == 0) g_with_i8 = true;
        else if (std::strcmp(argv[i], "--with-cpp") == 0) g_with_cpp = true;
        else if (std::strcmp(argv[i], "--with-w8") == 0) g_with_w8 = true;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) hsaco_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco128x64") == 0 && i + 1 < argc) hsaco128x64_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco128") == 0 && i + 1 < argc) hsaco128_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-old64") == 0 && i + 1 < argc) hsaco_old64_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-old128") == 0 && i + 1 < argc) hsaco_old128_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-q8-128x64") == 0 && i + 1 < argc) hsaco_q8_128x64_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-q8-128") == 0 && i + 1 < argc) hsaco_q8_128_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-i4-128x64") == 0 && i + 1 < argc) hsaco_i4_128x64_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-i4-128") == 0 && i + 1 < argc) hsaco_i4_128_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-fq4-128t") == 0 && i + 1 < argc) hsaco_fq4_128t_path = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco-i4-128t") == 0 && i + 1 < argc) hsaco_i4_128t_path = argv[++i];
    }
    hipDeviceProp_t prop{};
    HCK(hipGetDeviceProperties(&prop, 0));
    std::printf("sdot4-prefill-bench on %s (%s)\n", prop.name, prop.gcnArchName);

    auto load_fn = [](const char* path, const char* sym, hipModule_t& mod, hipFunction_t& fn) {
        if (!path) return;
        HCK(hipModuleLoad(&mod, path));
        HCK(hipModuleGetFunction(&fn, mod, sym));
        std::printf("loaded microkernel: %s (%s)\n", path, sym);
    };
    hipModule_t mod = nullptr, mod128x64 = nullptr, mod128 = nullptr, mod_old64 = nullptr, mod_old128 = nullptr;
    hipModule_t mod_q8_64 = nullptr, mod_q8_128 = nullptr, mod_i4_64 = nullptr, mod_i4_128 = nullptr;
    hipModule_t mod_fq4_128t = nullptr, mod_i4_128t = nullptr;
    load_fn(hsaco_path,          "fq4_sdot4_micro_64x64_f32",          mod,          g_asm_fn);
    load_fn(hsaco128x64_path,    "fq4_sdot4_micro_128x64_f32",         mod128x64,    g_asm128x64_fn);
    load_fn(hsaco128_path,       "fq4_sdot4_micro_128x128_f32",        mod128,       g_asm128_fn);
    load_fn(hsaco_old64_path,    "fq4_sdot4_micro_64x64_f32",          mod_old64,    g_asm_old64_fn);
    load_fn(hsaco_old128_path,   "fq4_sdot4_micro_128x128_f32",        mod_old128,   g_asm_old128_fn);
    load_fn(hsaco_q8_128x64_path,"fq4_sdot4_q8_256_128x64_f32",        mod_q8_64,    g_q8b_128x64_fn);
    load_fn(hsaco_q8_128_path,   "fq4_sdot4_q8_256_128x128_f32",       mod_q8_128,   g_q8b_128_fn);
    load_fn(hsaco_i4_128x64_path,"fq4_sdot8_q4_256_128x64_f32",        mod_i4_64,    g_i4_128x64_fn);
    load_fn(hsaco_i4_128_path,   "fq4_sdot8_q4_256_128x128_f32",       mod_i4_128,   g_i4_128_fn);
    load_fn(hsaco_fq4_128t_path, "fq4_sdot4_q8_256_128x64_128t_f32",   mod_fq4_128t, g_fq4_128t_fn);
    load_fn(hsaco_i4_128t_path,  "fq4_sdot8_q4_256_128x64_128t_f32",   mod_i4_128t,  g_i4_128t_fn);

    hipblasHandle_t h = nullptr;
    BCK(hipblasCreate(&h));
    rocblas_handle rb = nullptr;
    RBCK(rocblas_create_handle(&rb));
    char rb_ver[128] = {};
    rocblas_get_version_string(rb_ver, sizeof(rb_ver));
    std::printf("rocBLAS version: %s\n", rb_ver);

    std::mt19937 rng(20261221u);
    int fails = 0;
    fails += run_parity(h, 512,  128,  17, rng, true);
    fails += run_parity(h, 1024, 256,  65, rng, true);
    fails += run_parity(h, 6656, 128, 128, rng, true);
    fails += run_parity(h, 1024, 300, 192, rng, false); // WGM group_w=3 + partial BM
    fails += run_parity(h, 1024, 300, 193, rng, false); // WGM group_w=4 (64/128x64) / group_w=2 (128x128) + partial BM/BN
    fails += run_parity(h, 1024, 256, 320, rng, false); // WGM group_w=4+1 (64/128x64) / group_w=3 (128x128)
    const struct { int ty; const char* nm; } gguf_types[] = {
        {12, "Q4_K"}, {13, "Q5_K"}, {18, "IQ3_XXS"}, {21, "IQ3_S"}, {22, "IQ2_S"},
    };
    for (const auto& gt : gguf_types) {
        fails += run_gguf_sdot4_parity(gt.ty, gt.nm, 1024, 128, 65, rng);
    }
    if (g_with_w8) {
        const struct { int ty; const char* nm; } w8_types[] = {
            {8, "Q8_0"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {23, "IQ4_XS"},
        };
        for (const auto& wt : w8_types) {
            fails += run_w8_multiformat_check(rb, wt.ty, wt.nm, 1024, 160, 67, 32, false, 0, rng);
            fails += run_w8_multiformat_check(rb, wt.ty, wt.nm, 1024, 160, 67, 64, false, 0, rng);
            fails += run_w8_multiformat_check(rb, wt.ty, wt.nm, 1024, 160, 67, 128, false, 0, rng);
            fails += run_w8_multiformat_check(rb, wt.ty, wt.nm, 1024, 160, 67, 256, false, 0, rng);
        }
    }
    if (fails > 0) {
        std::fprintf(stderr, "PARITY FAILURES: %d\n", fails);
        RBCK(rocblas_destroy_handle(rb));
        BCK(hipblasDestroy(h));
        return 1;
    }
    if (parity_only) {
        run_accuracy_probe(rng);
        RBCK(rocblas_destroy_handle(rb));
        BCK(hipblasDestroy(h));
        return 0;
    }
    std::printf("\n");
    run_accuracy_probe(rng);
    if (g_with_w8) {
        std::printf("\n--- Multi-format W8 E2E (unpack + quant_f16 + sdot4 vs dequant_f16 + tuned rocBLAS HHS) ---\n");
        const struct { int ty; const char* nm; } w8_types[] = {
            {8, "Q8_0"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {23, "IQ4_XS"},
        };
        for (const auto& wt : w8_types) {
            run_w8_multiformat_check(rb, wt.ty, wt.nm, 2048, 8192, 2048, 64, true, iters, rng);
            run_w8_multiformat_check(rb, wt.ty, wt.nm, 2048, 8192, 2048, 128, true, iters, rng);
            run_w8_multiformat_check(rb, wt.ty, wt.nm, 2048, 8192, 2048, 256, true, iters, rng);
        }
        run_w8_multiformat_check(rb, 13, "Q5_K",   2048, 8192,  512, 128, true, iters, rng);
        run_w8_multiformat_check(rb, 13, "Q5_K",   2048, 8192, 1024, 128, true, iters, rng);
        run_w8_multiformat_check(rb, 23, "IQ4_XS", 2048, 4096, 1024, 128, true, iters, rng);
        run_w8_multiformat_check(rb, 23, "IQ4_XS", 2048, 4096, 2048, 128, true, iters, rng);
        run_w8_multiformat_check(rb, 13, "Q5_K",   4096, 2048, 2048, 64,  true, iters, rng);
        run_w8_multiformat_check(rb, 13, "Q5_K",   4096, 2048, 2048, 128, true, iters, rng);
    }

    const Shape shapes[] = {
        // Qwen4-35B-A3B dense shapes
        {"q4_qkv",     2048,  8192,  512},
        {"q4_qkv",     2048,  8192, 1024},
        {"q4_qkv",     2048,  8192, 2048},
        {"q4_gate",    2048,  4096,  512},
        {"q4_gate",    2048,  4096, 1024},
        {"q4_gate",    2048,  4096, 2048},
        {"q4_out",     4096,  2048,  512},
        {"q4_out",     4096,  2048, 1024},
        {"q4_out",     4096,  2048, 2048},
        // Muse-Glimmer 1.5 dense shapes
        {"gl_q",       6656,  4096,  512},
        {"gl_q",       6656,  4096, 1024},
        {"gl_q",       6656,  4096, 2048},
        {"gl_o",       4096,  6656,  512},
        {"gl_o",       4096,  6656, 1024},
        {"gl_o",       4096,  6656, 2048},
        {"gl_ffn_gu",  6656, 19968,  512},
        {"gl_ffn_gu",  6656, 19968, 1024},
        {"gl_ffn_gu",  6656, 19968, 2048},
        {"gl_ffn_dn", 19968,  6656,  512},
        {"gl_ffn_dn", 19968,  6656, 1024},
        {"gl_ffn_dn", 19968,  6656, 2048},
    };
    std::printf("\nNote: '*' marks shapes using verified RX 6800 rocBLAS HHS solution index; 'E' = end-to-end incl. quant/dequant.\n");
    for (const auto& sh : shapes) run_bench(h, rb, sh, iters, rng);
    RBCK(rocblas_destroy_handle(rb));
    BCK(hipblasDestroy(h));
    return 0;
}

