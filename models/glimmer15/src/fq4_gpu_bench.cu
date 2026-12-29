// engine/src/glimmer15/fq4_gpu_bench.cu
// Standalone parity + effective-bandwidth bench for native Wave32 FQ4_256 RDNA2 kernels
// (k_fq4_mmvq, k_fq4_raw_mmvq, k_fq4_gu_swiglu_q81, k_fq4_dequant_f16) at Muse-Glimmer 1.5 shapes.
//
// Compile-verified 0-GPU; run on RX 6800 (gfx1030) once GPU-LOCK clears and user lifts 0-GPU hold.

#include "glimmer_hip_compat.cuh"
#include "glimmer_int4_rdna2.cuh"
#include "fq4_cpu_avx2.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::glimmer;

namespace {

inline void hip_check(hipError_t e, const char* what, int line) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s:%d: %s\n", what, line, hipGetErrorString(e));
        std::exit(2);
    }
}
#define HCK(x) hip_check((x), __FILE__, __LINE__)

struct Shape {
    const char* name;
    int n_in;
    int n_out;
};

double rel_l1_err(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        num += std::fabs(double(got[i]) - double(ref[i]));
        den += std::fabs(double(ref[i]));
    }
    return den > 0.0 ? num / den : num;
}

double max_abs_err(const std::vector<float>& got, const std::vector<float>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) m = std::max(m, std::fabs(double(got[i]) - double(ref[i])));
    return m;
}

void fill_random_meta(std::mt19937& rng, int n_in, int n_out,
                      std::vector<uint8_t>& packed,
                      std::vector<uint16_t>& scale,
                      std::vector<uint16_t>& off,
                      std::vector<fq4_cpu::BlockFq4_256>& fq4_blocks) {
    const int n_kb = n_in >> 8;
    const size_t total_blk = static_cast<size_t>(n_out) * n_kb;
    packed.resize(total_blk * 128);
    scale.resize(total_blk);
    off.resize(total_blk);
    fq4_blocks.resize(total_blk);

    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> sc_d(0.002f, 0.04f);
    std::uniform_real_distribution<float> of_d(-8.5f, -6.5f);
    for (size_t i = 0; i < total_blk * 128; ++i) packed[i] = static_cast<uint8_t>(byte_d(rng));
    for (size_t i = 0; i < total_blk; ++i) {
        scale[i] = fq4_cpu::f32_to_fp16_rn(sc_d(rng));
        off[i] = fq4_cpu::f32_to_fp16_rn(of_d(rng));
    }
    fq4_cpu::repack_meta_to_fq4(packed.data(), scale.data(), off.data(),
                                fq4_blocks.data(), static_cast<int64_t>(total_blk));
}

int run_parity(int n_in, int n_out, int T, std::mt19937& rng) {
    const int n_q8 = n_in >> 5;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scale, off;
    std::vector<fq4_cpu::BlockFq4_256> h_w;
    fill_random_meta(rng, n_in, n_out, packed, scale, off, h_w);

    std::vector<float> h_x(static_cast<size_t>(T) * n_in);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : h_x) v = nd(rng);

    std::vector<fq4_cpu::BlockQ8_1> h_xq(static_cast<size_t>(T) * n_q8);
    for (int t = 0; t < T; ++t) {
        fq4_cpu::quantize_q8_1_row(h_x.data() + static_cast<size_t>(t) * n_in,
                                   h_xq.data() + static_cast<size_t>(t) * n_q8, n_in);
    }

    // CPU scalar reference over FQ4_256
    std::vector<float> ref(static_cast<size_t>(T) * n_out, 0.0f);
    const int n_kb = n_in >> 8;
    for (int t = 0; t < T; ++t) {
        const auto* xq = h_xq.data() + static_cast<size_t>(t) * n_q8;
        for (int r = 0; r < n_out; ++r) {
            ref[static_cast<size_t>(t) * n_out + r] =
                fq4_cpu::fq4_dot_q8_1_scalar(h_w.data() + static_cast<size_t>(r) * n_kb, xq, n_in);
        }
    }

    // GPU buffers
    uint8_t *d_w = nullptr, *d_wp = nullptr, *d_xq = nullptr;
    uint16_t *d_ws = nullptr, *d_wo = nullptr;
    float* d_y = nullptr;
    __half* d_f16 = nullptr;
    const size_t w_bytes = h_w.size() * sizeof(fq4_cpu::BlockFq4_256);
    const size_t xq_bytes = h_xq.size() * sizeof(fq4_cpu::BlockQ8_1);
    const size_t y_bytes = static_cast<size_t>(T) * n_out * sizeof(float);

    HCK(hipMalloc(&d_w, w_bytes));
    HCK(hipMalloc(&d_wp, packed.size()));
    HCK(hipMalloc(&d_ws, scale.size() * 2));
    HCK(hipMalloc(&d_wo, off.size() * 2));
    HCK(hipMalloc(&d_xq, xq_bytes));
    HCK(hipMalloc(&d_y, y_bytes));
    HCK(hipMalloc(&d_f16, static_cast<size_t>(n_out) * n_in * sizeof(__half)));

    HCK(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_wp, packed.data(), packed.size(), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_ws, scale.data(), scale.size() * 2, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_wo, off.data(), off.size() * 2, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_xq, h_xq.data(), xq_bytes, hipMemcpyHostToDevice));

    // 1. k_fq4_mmvq
    if (!fq4::launch_fq4_mmvq(d_w, d_xq, d_y, n_in, n_out, T, nullptr)) return 1;
    HCK(hipDeviceSynchronize());
    std::vector<float> got_fq4(static_cast<size_t>(T) * n_out);
    HCK(hipMemcpy(got_fq4.data(), d_y, y_bytes, hipMemcpyDeviceToHost));
    const double e_fq4 = rel_l1_err(got_fq4, ref);
    const double m_fq4 = max_abs_err(got_fq4, ref);

    // 2. k_fq4_raw_mmvq
    if (!fq4::launch_fq4_raw_mmvq(d_wp, d_ws, d_wo, d_xq, d_y, n_in, n_out, T, nullptr)) return 1;
    HCK(hipDeviceSynchronize());
    std::vector<float> got_raw(static_cast<size_t>(T) * n_out);
    HCK(hipMemcpy(got_raw.data(), d_y, y_bytes, hipMemcpyDeviceToHost));
    const double e_raw = rel_l1_err(got_raw, ref);
    const double m_raw = max_abs_err(got_raw, ref);

    // 3. k_fq4_dequant_f16 parity (check first 4096 elems)
    fq4::launch_fq4_dequant_f16(d_w, d_f16, n_out, n_in, nullptr);
    HCK(hipDeviceSynchronize());
    const size_t chk = std::min<size_t>(4096, static_cast<size_t>(n_out) * n_in);
    std::vector<uint16_t> got_h(chk);
    HCK(hipMemcpy(got_h.data(), d_f16, chk * 2, hipMemcpyDeviceToHost));
    double dq_max = 0.0;
    for (size_t idx = 0; idx < chk; ++idx) {
        const int row = static_cast<int>(idx / n_in);
        const int col = static_cast<int>(idx % n_in);
        const int kb = col >> 8;
        const int rem = col & 255;
        const int sb = rem >> 5;
        const int j = rem & 31;
        const auto& b = h_w[static_cast<size_t>(row) * n_kb + kb];
        const uint8_t byte = b.qs[sb * 16 + (j & 15)];
        const int q = (j >= 16) ? (byte >> 4) : (byte & 0x0F);
        const float want = (static_cast<float>(q) + fq4_cpu::fp16_to_f32(b.off)) * fq4_cpu::fp16_to_f32(b.d);
        dq_max = std::max(dq_max, std::fabs(double(fq4_cpu::fp16_to_f32(got_h[idx])) - double(want)));
    }

    const bool ok = (e_fq4 < 1e-4 && e_raw < 1e-4 && dq_max < 2e-2);
    std::printf("parity %-10s (%5dx%-5d) T=%2d | fq4_rel=%.2e max=%.2e | raw_rel=%.2e max=%.2e | deq_max=%.2e %s\n",
                "check", n_in, n_out, T, e_fq4, m_fq4, e_raw, m_raw, dq_max, ok ? "PASS" : "FAIL");

    HCK(hipFree(d_w)); HCK(hipFree(d_wp)); HCK(hipFree(d_ws)); HCK(hipFree(d_wo));
    HCK(hipFree(d_xq)); HCK(hipFree(d_y)); HCK(hipFree(d_f16));
    return ok ? 0 : 1;
}

int run_gu_parity(int n_in, int n_ff, int T, std::mt19937& rng) {
    const int n_kb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const int n_ff_q8 = n_ff >> 5;
    std::vector<uint8_t> pg, pu;
    std::vector<uint16_t> sg, og, su, ou;
    std::vector<fq4_cpu::BlockFq4_256> h_wg, h_wu;
    fill_random_meta(rng, n_in, n_ff, pg, sg, og, h_wg);
    fill_random_meta(rng, n_in, n_ff, pu, su, ou, h_wu);

    std::vector<float> h_x(static_cast<size_t>(T) * n_in);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : h_x) v = nd(rng);
    std::vector<fq4_cpu::BlockQ8_1> h_xq(static_cast<size_t>(T) * n_q8);
    for (int t = 0; t < T; ++t) {
        fq4_cpu::quantize_q8_1_row(h_x.data() + static_cast<size_t>(t) * n_in,
                                   h_xq.data() + static_cast<size_t>(t) * n_q8, n_in);
    }

    std::vector<float> ref_act(static_cast<size_t>(T) * n_ff);
    for (int t = 0; t < T; ++t) {
        const auto* xq = h_xq.data() + static_cast<size_t>(t) * n_q8;
        for (int r = 0; r < n_ff; ++r) {
            const float g = fq4_cpu::fq4_dot_q8_1_scalar(h_wg.data() + static_cast<size_t>(r) * n_kb, xq, n_in);
            const float u = fq4_cpu::fq4_dot_q8_1_scalar(h_wu.data() + static_cast<size_t>(r) * n_kb, xq, n_in);
            ref_act[static_cast<size_t>(t) * n_ff + r] = (g / (1.0f + std::exp(-g))) * u;
        }
    }

    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_xq = nullptr, *d_yq = nullptr;
    HCK(hipMalloc(&d_wg, h_wg.size() * sizeof(fq4_cpu::BlockFq4_256)));
    HCK(hipMalloc(&d_wu, h_wu.size() * sizeof(fq4_cpu::BlockFq4_256)));
    HCK(hipMalloc(&d_xq, h_xq.size() * sizeof(fq4_cpu::BlockQ8_1)));
    HCK(hipMalloc(&d_yq, static_cast<size_t>(T) * n_ff_q8 * sizeof(fq4_cpu::BlockQ8_1)));
    HCK(hipMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(fq4_cpu::BlockFq4_256), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(fq4_cpu::BlockFq4_256), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(fq4_cpu::BlockQ8_1), hipMemcpyHostToDevice));

    if (!fq4::launch_fq4_gu_swiglu_q81(d_wg, d_wu, d_xq, d_yq, n_in, n_ff, T, nullptr)) return 1;
    HCK(hipDeviceSynchronize());
    std::vector<fq4_cpu::BlockQ8_1> h_yq(static_cast<size_t>(T) * n_ff_q8);
    HCK(hipMemcpy(h_yq.data(), d_yq, h_yq.size() * sizeof(fq4_cpu::BlockQ8_1), hipMemcpyDeviceToHost));

    std::vector<float> got(static_cast<size_t>(T) * n_ff);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < n_ff_q8; ++b) {
            const auto& blk = h_yq[static_cast<size_t>(t) * n_ff_q8 + b];
            const float d = fq4_cpu::fp16_to_f32(blk.d);
            for (int j = 0; j < 32; ++j) got[static_cast<size_t>(t) * n_ff + b * 32 + j] = d * static_cast<float>(blk.qs[j]);
        }
    }
    const double rel = rel_l1_err(got, ref_act);
    const bool ok = (rel < 2e-2);
    std::printf("parity gu_swiglu  (%5dx%-5d) T=%2d | q8_rel_l1=%.2e %s\n", n_in, n_ff, T, rel, ok ? "PASS" : "FAIL");

    HCK(hipFree(d_wg)); HCK(hipFree(d_wu)); HCK(hipFree(d_xq)); HCK(hipFree(d_yq));
    return ok ? 0 : 1;
}

void run_bench(const Shape& sh, int T, int iters, std::mt19937& rng) {
    const int n_kb = sh.n_in >> 8;
    const int n_q8 = sh.n_in >> 5;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scale, off;
    std::vector<fq4_cpu::BlockFq4_256> h_w;
    fill_random_meta(rng, sh.n_in, sh.n_out, packed, scale, off, h_w);

    const size_t w_bytes = h_w.size() * sizeof(fq4_cpu::BlockFq4_256);
    const size_t xq_bytes = static_cast<size_t>(T) * n_q8 * sizeof(fq4_cpu::BlockQ8_1);
    const size_t y_bytes = static_cast<size_t>(T) * sh.n_out * sizeof(float);

    uint8_t *d_w = nullptr, *d_wp = nullptr, *d_xq = nullptr;
    uint16_t *d_ws = nullptr, *d_wo = nullptr;
    float* d_y = nullptr;
    HCK(hipMalloc(&d_w, w_bytes));
    HCK(hipMalloc(&d_wp, packed.size()));
    HCK(hipMalloc(&d_ws, scale.size() * 2));
    HCK(hipMalloc(&d_wo, off.size() * 2));
    HCK(hipMalloc(&d_xq, xq_bytes));
    HCK(hipMalloc(&d_y, y_bytes));
    HCK(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_wp, packed.data(), packed.size(), hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_ws, scale.data(), scale.size() * 2, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_wo, off.data(), off.size() * 2, hipMemcpyHostToDevice));
    HCK(hipMemset(d_xq, 1, xq_bytes));

    hipEvent_t e0, e1;
    HCK(hipEventCreate(&e0));
    HCK(hipEventCreate(&e1));

    auto time_fn = [&](auto fn) -> float {
        for (int i = 0; i < 5; ++i) fn();
        HCK(hipDeviceSynchronize());
        HCK(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) fn();
        HCK(hipEventRecord(e1));
        HCK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HCK(hipEventElapsedTime(&ms, e0, e1));
        return ms / static_cast<float>(iters);
    };

    const float ms_fq4 = time_fn([&] { fq4::launch_fq4_mmvq(d_w, d_xq, d_y, sh.n_in, sh.n_out, T, nullptr); });
    const float ms_raw = time_fn([&] { fq4::launch_fq4_raw_mmvq(d_wp, d_ws, d_wo, d_xq, d_y, sh.n_in, sh.n_out, T, nullptr); });
    const double gb_fq4 = (double(w_bytes) / 1e9) / (ms_fq4 / 1e3);
    const double gb_raw = (double(packed.size() + scale.size() * 2 + off.size() * 2) / 1e9) / (ms_raw / 1e3);

    std::printf("bench  %-10s (%5dx%-5d) T=%2d | fq4=%.3fms (%.1f GB/s) | raw=%.3fms (%.1f GB/s) | n_kb=%d\n",
                sh.name, sh.n_in, sh.n_out, T, ms_fq4, gb_fq4, ms_raw, gb_raw, n_kb);

    HCK(hipEventDestroy(e0)); HCK(hipEventDestroy(e1));
    HCK(hipFree(d_w)); HCK(hipFree(d_wp)); HCK(hipFree(d_ws)); HCK(hipFree(d_wo));
    HCK(hipFree(d_xq)); HCK(hipFree(d_y));
}

} // namespace

int main(int argc, char** argv) {
    bool parity_only = false;
    int iters = 40;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    int dev = 0;
    HCK(hipGetDevice(&dev));
    hipDeviceProp_t prop{};
    HCK(hipGetDeviceProperties(&prop, dev));
    std::printf("fq4-gpu-bench on %s (%s)\n", prop.name, prop.gcnArchName);

    std::mt19937 rng(20261221u);
    int fails = 0;
    const int ts[] = {1, 8, 15, 16};
    for (int T : ts) {
        fails += run_parity(6656, 256, T, rng);
        fails += run_parity(6656, 512, T, rng);
        fails += run_gu_parity(6656, 512, T, rng);
    }
    if (fails > 0) {
        std::fprintf(stderr, "PARITY FAILURES: %d\n", fails);
        return 1;
    }
    if (parity_only) return 0;

    const Shape shapes[] = {
        {"k_or_v", 6656, 256},
        {"q_or_g", 6656, 4096},
        {"ffn_gu", 6656, 19968},
        {"ffn_dn", 19968, 6656},
    };
    for (const auto& sh : shapes) {
        for (int T : ts) run_bench(sh, T, iters, rng);
    }
    return 0;
}
