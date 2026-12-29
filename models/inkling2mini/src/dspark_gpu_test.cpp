// src/inkling2mini/dspark_gpu_test.cpp - M3c-6: the GPU phase's first block on real HIP.
// (1) The ForwardHooks tap capture: rows on the device flow D2D into the right slots (visits
//     5/23/41 -> 0..2, the final-state marker -> 3, ring row pos % tap_rows).
// (2) The mix kernel against dspark_mix_host: mixes 0..2 to the layer buffers, mix 3 to the fr
//     ring row, pos3 once per row - tolerances tight (fp32 sums in different orders).
// Small footprint, no model. Build: HIP language, links hip::host.

#include "strata/inkling2/dspark_hook.hpp"
#include "strata/inkling2/dspark_kernels.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <random>
#include <string>
#include <vector>

using namespace strata::inkling2;

namespace {

int failures = 0;
void check(bool value, const char* description) {
    if (!value) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", description);
    }
}
#define CK(x) check((x) == hipSuccess, #x)

struct HipOps final : strata::core::PoolDeviceOps {
    uint8_t* device_alloc(size_t n) override { void* p = nullptr; hipMalloc(&p, n); return (uint8_t*) p; }
    void device_free(uint8_t* p) override { (void)hipFree(p); }
    void host_to_device_async(uint8_t* d, const void* s, size_t n, void* st) override {
        (void)hipMemcpyAsync(d, s, n, hipMemcpyHostToDevice, (hipStream_t) st);
    }
    uint8_t* host_alloc_mapped(size_t n) override { void* p = nullptr; hipHostMalloc(&p, n, hipHostMallocMapped); return (uint8_t*) p; }
    void host_free(uint8_t* p) override { (void)hipHostFree(p); }
    void device_copy_async(uint8_t* d, const uint8_t* s, size_t n, void* st) override {
        (void)hipMemcpyAsync(d, s, n, hipMemcpyDeviceToDevice, (hipStream_t) st);
    }
    void device_synchronize() override { (void)hipDeviceSynchronize(); }
};

} // namespace

int main() {
    HipOps ops;

    // ---- (1) the tap capture ----
    {
        constexpr int kTapRows = 8;
        std::string err;
        DsparkTapCapture cap;
        check(cap.init(kTapRows, 48, &ops, err), "tap capture init");
        // one device row buffer we rewrite per call (like the walk's hid buffer)
        float* row = (float*) ops.device_alloc((size_t) kDsWidth * 4);
        std::vector<float> host_row(kDsWidth);
        hipStream_t st = nullptr;
        CK(hipStreamCreate(&st));

        ForwardHooks hooks{&DsparkTapCapture::hook, &cap};
        const int visits[4] = {5, 23, 41, 48};
        const int poss[4] = {10, 11, 12, 13};
        for (int i = 0; i < 4; ++i) {
            for (int c = 0; c < kDsWidth; ++c) host_row[c] = (float) (i * 1000 + c % 17) * 0.5f;
            CK(hipMemcpy(row, host_row.data(), kDsWidth * 4, hipMemcpyHostToDevice));
            hooks.tap(hooks.ctx, visits[i], row, poss[i], st);
        }
        CK(hipStreamSynchronize(st));
        check(cap.filled == 4, "four rows captured");
        // read the slots back: slot i row poss[i] % 8
        std::vector<float> back(kDsWidth);
        bool slots_ok = true;
        for (int i = 0; i < 4; ++i) {
            CK(hipMemcpy(back.data(), cap.slot(i) + (poss[i] % kTapRows) * kDsWidth, kDsWidth * 4,
                         hipMemcpyDeviceToHost));
            for (int c = 0; c < kDsWidth; ++c)
                slots_ok &= std::fabs(back[c] - (float) (i * 1000 + c % 17) * 0.5f) < 1e-6f;
        }
        check(slots_ok, "each visit's row landed in its slot at pos % tap_rows");
        // a visit without a slot does nothing
        hooks.tap(hooks.ctx, 7, row, 20, st);
        CK(hipStreamSynchronize(st));
        check(cap.filled == 4, "unslotted visits are ignored");
        ops.device_free((uint8_t*) row);
        cap.free(&ops);
        CK(hipStreamDestroy(st));
    }

    // ---- (2) the mix kernel vs the CPU reference ----
    {
        constexpr int kRows = 8;
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        std::vector<float> tap((size_t) kDsTargets * kRows * kDsWidth);
        for (auto& v : tap) v = u(rng);
        DsMixArgs a;
        std::vector<float> alpha(kDsMixes * kDsTargets), norms((size_t) kDsMixes * kDsWidth);
        // a real softmax'd alpha (positive rows summing to 1) and positive norm weights
        std::mt19937 arng(5);
        for (int j = 0; j < kDsMixes; ++j) {
            float s = 0.f;
            for (int k = 0; k < kDsTargets; ++k) { alpha[j * 4 + k] = std::exp((float) (arng() % 7) - 3.f); s += alpha[j * 4 + k]; }
            for (int k = 0; k < kDsTargets; ++k) alpha[j * 4 + k] /= s;
        }
        for (auto& v : norms) v = 0.5f + 0.5f * std::fabs(u(rng));
        a.alpha = alpha.data();
        for (int j = 0; j < kDsMixes; ++j) a.norm[j] = norms.data() + (size_t) j * kDsWidth;
        a.eps = 1e-6f;
        std::vector<int32_t> pos(kRows);
        for (int r = 0; r < kRows; ++r) pos[r] = 100 + r * 3;   // fr cells 4..25 mod 16

        // CPU reference
        std::vector<float> out_h((size_t) (kDsMixes - 1) * kRows * kDsWidth), fr_h((size_t) 16 * kDsWidth);
        std::vector<int32_t> pos3_h((size_t) kRows * 3);
        dspark_mix_host(tap.data(), (int64_t) kRows * kDsWidth, kRows, a, out_h.data(),
                        (int64_t) kRows * kDsWidth, pos.data(), fr_h.data(), 16, pos3_h.data());

        // device run
        float *d_tap, *d_out, *d_fr, *d_alpha, *d_norm;
        int32_t *d_pos, *d_pos3;
        float* d_norms[4];
        d_tap = (float*) ops.device_alloc(tap.size() * 4);
        d_out = (float*) ops.device_alloc(out_h.size() * 4);
        d_fr = (float*) ops.device_alloc(fr_h.size() * 4);
        d_alpha = (float*) ops.device_alloc(alpha.size() * 4);
        d_norm = (float*) ops.device_alloc(norms.size() * 4);
        d_pos = (int32_t*) ops.device_alloc(pos.size() * 4);
        d_pos3 = (int32_t*) ops.device_alloc(pos3_h.size() * 4);
        float** d_norm_arr = (float**) ops.device_alloc(4 * sizeof(float*));
        CK(hipMemcpy(d_tap, tap.data(), tap.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_alpha, alpha.data(), alpha.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_norm, norms.data(), norms.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_pos, pos.data(), pos.size() * 4, hipMemcpyHostToDevice));
        for (int j = 0; j < 4; ++j) d_norms[j] = d_norm + (size_t) j * kDsWidth;
        CK(hipMemcpy(d_norm_arr, d_norms, 4 * sizeof(float*), hipMemcpyHostToDevice));

        DsMixArgs da;
        da.alpha = d_alpha;
        for (int j = 0; j < kDsMixes; ++j) da.norm[j] = d_norms[j];
        da.eps = a.eps;
        hipStream_t st = nullptr;
        std::string err;
        check(dspark_mix(d_tap, (int64_t) kRows * kDsWidth, kRows, da, d_out,
                         (int64_t) kRows * kDsWidth, d_pos, d_fr, 16, d_pos3, st, err),
              "the mix kernel launches");
        CK(hipDeviceSynchronize());

        std::vector<float> out_d(out_h.size()), fr_d(fr_h.size());
        std::vector<int32_t> pos3_d(pos3_h.size());
        CK(hipMemcpy(out_d.data(), d_out, out_d.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(fr_d.data(), d_fr, fr_d.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(pos3_d.data(), d_pos3, pos3_d.size() * 4, hipMemcpyDeviceToHost));

        double max_rel = 0.0;
        for (size_t i = 0; i < out_d.size(); ++i) {
            const double denom = 1.0 + std::fabs((double) out_h[i]);
            max_rel = std::max(max_rel, std::fabs((double) out_d[i] - out_h[i]) / denom);
        }
        check(max_rel < 2e-5, "mixes 0..2 match the CPU reference (rel)");
        double max_fr = 0.0;
        for (size_t i = 0; i < fr_d.size(); ++i)
            max_fr = std::max(max_fr, std::fabs((double) fr_d[i] - fr_h[i]) / (1.0 + std::fabs(fr_h[i])));
        check(max_fr < 2e-5, "mix 3 matches the fr ring row (rel)");
        bool p3 = true;
        for (size_t i = 0; i < pos3_d.size(); ++i) p3 &= pos3_d[i] == pos3_h[i];
        check(p3, "pos3 matches");

        ops.device_free((uint8_t*) d_tap); ops.device_free((uint8_t*) d_out);
        ops.device_free((uint8_t*) d_fr); ops.device_free((uint8_t*) d_alpha);
        ops.device_free((uint8_t*) d_norm); ops.device_free((uint8_t*) d_pos);
        ops.device_free((uint8_t*) d_pos3); ops.device_free((uint8_t*) d_norm_arr);
    }

    if (true) { // ---- the markov-context chain: the GPU step vs the host reference ----
    HipOps mops;
        const int64_t rank = 256, n_vocab = 8192;
        const int n_blocks = 2, block_drafts = 4;
        const int n_tok = n_blocks * block_drafts;
        std::mt19937_64 mrng(987654321);
        std::uniform_real_distribution<float> md(-2.f, 2.f);
        std::vector<uint16_t> w1((size_t) n_vocab * rank);
        std::vector<float> w1f((size_t) n_vocab * rank), w2((size_t) n_vocab * rank);
        for (size_t i = 0; i < w1.size(); ++i) {
            const float v = md(mrng);
            uint32_t bits;
            memcpy(&bits, &v, 4);
            w1[i] = (uint16_t) (bits >> 16);
            uint32_t back = (uint32_t) w1[i] << 16;
            memcpy(&w1f[i], &back, 4);
        }
        for (auto& v : w2) v = md(mrng);
        std::vector<float> base((size_t) n_tok * n_vocab);
        for (auto& v : base) v = md(mrng) * 4.f;

        uint8_t* dw1 = mops.device_alloc(w1.size() * 2);
        float* dw2 = (float*) mops.device_alloc(w2.size() * 4);
        float* dbase = (float*) mops.device_alloc(base.size() * 4);
        float* dcols = (float*) mops.device_alloc(base.size() * 4);
        int64_t* dprev = (int64_t*) mops.device_alloc((size_t) n_blocks * 8);
        float* dw1prev = (float*) mops.device_alloc((size_t) n_blocks * rank * 4);
        const int chunks = (int) ((n_vocab + 255) / 256);
        float* dcbv = (float*) mops.device_alloc((size_t) chunks * n_blocks * 4);
        int* dcbi = (int*) mops.device_alloc((size_t) chunks * n_blocks * 4);
        hipMemcpy(dw1, w1.data(), w1.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(dw2, w2.data(), w2.size() * 4, hipMemcpyHostToDevice);
        hipMemcpy(dbase, base.data(), base.size() * 4, hipMemcpyHostToDevice);
        std::vector<int64_t> prev((size_t) n_blocks, 42);
        hipMemcpy(dprev, prev.data(), prev.size() * 8, hipMemcpyHostToDevice);

        std::vector<float> cols_host((size_t) n_tok * n_vocab);
        std::vector<int64_t> prev_host((size_t) n_tok);
        if (!dspark_markov_chain_host(w1f.data(), w2.data(), rank, n_vocab, 42, n_blocks,
                                      block_drafts, base.data(), cols_host.data(), prev_host.data())) {
            std::printf("markov: the host chain failed\n");
            ++failures;
        }
        for (int i = 1; i < block_drafts; ++i) {
            std::string merr;
            if (!dspark_markov_step_gpu((const uint16_t*) dw1, dw2, dbase, dcols, dprev, dw1prev,
                                        dcbv, dcbi, rank, n_vocab, n_blocks, block_drafts, i,
                                        nullptr, merr)) {
                std::printf("markov: the gpu step failed: %s\n", merr.c_str());
                ++failures;
                break;
            }
            std::vector<float> cols_gpu((size_t) n_tok * n_vocab);
            std::vector<int64_t> prev_gpu((size_t) n_blocks);
            hipMemcpy(cols_gpu.data(), dcols, cols_gpu.size() * 4, hipMemcpyDeviceToHost);
            hipMemcpy(prev_gpu.data(), dprev, prev_gpu.size() * 8, hipMemcpyDeviceToHost);
            if (i == 1) {   // the dot diff at v=0, position 1: gpu vs host vs a manual float dot
                const size_t row = (size_t) block_drafts;   // b=0, i=1
                double dot_ref = 0;
                for (int r = 0; r < rank; ++r) dot_ref += (double) w2[(size_t) r] * (double) w1f[(size_t) 42 * rank + r];
                const float gpu_dot = cols_gpu[(size_t) n_vocab + 0] - base[(size_t) n_vocab + 0];
                const float host_dot = cols_host[(size_t) n_vocab + 0] - base[(size_t) n_vocab + 0];
                std::printf("markov i=1: dot ref %.6f gpu %.6f host %.6f (base %.6f)\n",
                            dot_ref, gpu_dot, host_dot, base[(size_t) n_vocab + 0]);
            }
            double mx = 0;
            size_t mx_v = 0;
            int mx_b = 0;
            // the step writes only position i's row; position 0 is the base pass-through
            for (int b = 0; b < n_blocks; ++b) {
                const size_t row = (size_t) b * block_drafts + i;
                for (int v2 = 0; v2 < n_vocab; ++v2) {
                    const double d = std::fabs(cols_gpu[row * (size_t) n_vocab + v2] -
                                               cols_host[row * (size_t) n_vocab + v2]);
                    if (d > mx) { mx = d; mx_v = v2; mx_b = b; }
                }
                if (prev_gpu[(size_t) b] != prev_host[(size_t) b * block_drafts + i]) ++failures;
            }
            if (mx > 1e-2) {
                std::printf("markov i=%d: the worst v=%zu b=%d: gpu %.5f host %.5f\n", i, mx_v, mx_b,
                            cols_gpu[mx_b * block_drafts * 0 + (size_t) i * n_vocab + mx_v] - base[(size_t) i * n_vocab + mx_v],
                            cols_host[(size_t) i * n_vocab + mx_v] - base[(size_t) i * n_vocab + mx_v]);
                std::printf("markov i=%d: max|gpu-host| = %.6f exceeds the tolerance\n", i, mx);
                ++failures;
            }
        }
        std::printf("markov: chain checks done (%d failures so far)\n", failures);
    }

    if (failures == 0) {
        std::printf("dspark_gpu_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "dspark_gpu_test: %d checks FAILED\n", failures);
    return 1;
}
