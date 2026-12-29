// tests/hip/glimmer_iq2xxs_test.cpp - the IQ2_XXS (GGML type 16) Wave32 decode kernel of the glimmer engine
// (src/glimmer15/glimmer_iq2xxs.cuh) on the real card.  Modelled on tests/hip/nvfp4_rdna2.cpp.  Compile-only on 23.12.2026 (no GPU
// was used for the kernel's development); the run gates are below, the lead runs them:
//
//   (1) dequant: 16 super-blocks whose 512 index slots cover every one of the 256 iq2xxs_grid codes twice and whose 128
//       sub-blocks cover every 4-bit scale (ls = 2*s + 1) eight times, random 7-bit sign patterns plus the edge patterns 0x00,
//       0x7F, 0x55, 0x2A, 16 fp16 d values (sign, tiny, huge): the kernel's own LDS-staged codebook + sign decode, scaled by
//       db = d * (0.5 + scale) * 0.25, BIT-EXACT against the CPU reference dequant (strata/quant/dequant.cpp:364, copied below).
//   (2) mmvq at the Muse-Glimmer 1.5 30B IQ2_XXS shapes (gate/up 6656->19968, down 19968->6656, wo 4096->6656, wk/wv 6656->256)
//       for T = 1, 2, 3, 5, 8, 16 against random valid IQ2_XXS weights and a reference q8_1 activation:
//         (a) bitwise against a CPU emulation of the kernel's own order (per-lane fmaf chain over kbx = lane>>3 + 4j, then the
//             xor-16/8/4/2/1 tree) - which is mmvq_multi_kernel<16, NC>'s order with its v_fmac_f32 contraction, i.e. today's path;
//         (b) rel-L1 <= 1e-5 against the FP64 value of the reference's own arithmetic (sub-block partials (dw*d8) * trunc(sumi*ls/8),
//             summed exactly): the kernel's deviation from it is fp32 accumulation only.  The gap to the true dot of the
//             dequantized weights (~3e-5 on random weights) is ggml's `sumi * ls / 8` truncation, printed for information.
//   (3) timing: six 32 MB IQ2_XXS matrices (K = 6656, N = 18648) rotated over 200 iterations so every call streams from DRAM
//       past the 128 MiB Infinity Cache: effective GB/s = weight bytes / time, with the activation and codebook bytes reported
//       apart; then the real shapes.  Prints the implied whole-model step time at that rate (8.63 GB of weights).
//
// Exit code 0 = every gate passes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "glimmer15/glimmer_iq2xxs.cuh"

using namespace strata::glimmer::iq2xxs;

// The reference codebook and sign tables: engine/include/strata/quant/strata-quant-common.h:499-619 verbatim (ggml's
// iq2xxs_grid / ksigns_iq2xs / kmask_iq2xs).  The __device__ copies the kernel header pulls in are not data in the host
// pass, so the CPU references use these; gate (0) checks the device's table against them bit for bit.
static const uint64_t kRefGrid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};
static const uint8_t kRefKSigns[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};
static const uint8_t kRefKMask[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };

#define CHECK_HIP(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); return 2; } } while (0)
static void hf(void* p) { if (p) { hipError_t e = hipFree(p); (void) e; } }   // a free whose result does not gate anything
static void he(hipEvent_t e) { hipError_t r = hipEventDestroy(e); (void) r; }


// (0) the device's codebook, read from global and through the kernel's own LDS staging, is the reference copy bit for bit.
__global__ void __launch_bounds__(32) test_copy_grid_kernel(uint64_t* __restrict__ out_global, uint64_t* __restrict__ out_lds) {
    GLIMMER_IQ2_SHARED_ALIGN16(uint32_t, s_grid, kGridWords);
    for (int i = threadIdx.x; i < 256; i += 32) out_global[i] = iq2xxs_grid[i];
    iq2_stage_grid(s_grid, threadIdx.x, 32);
    iq2_sync_lds();
    const uint64_t* lds = reinterpret_cast<const uint64_t*>(s_grid);
    for (int i = threadIdx.x; i < 256; i += 32) out_lds[i] = lds[i];
}

static int gate_grid() {
    uint64_t *d_g = nullptr, *d_l = nullptr;
    CHECK_HIP(hipMalloc(&d_g, 2048)); CHECK_HIP(hipMalloc(&d_l, 2048));
    test_copy_grid_kernel<<<1, 32>>>(d_g, d_l);
    CHECK_HIP(hipGetLastError()); CHECK_HIP(hipDeviceSynchronize());
    uint64_t g[256], l[256];
    CHECK_HIP(hipMemcpy(g, d_g, 2048, hipMemcpyDeviceToHost)); CHECK_HIP(hipMemcpy(l, d_l, 2048, hipMemcpyDeviceToHost));
    int bad_g = 0, bad_l = 0;
    for (int i = 0; i < 256; ++i) { bad_g += (g[i] != kRefGrid[i]); bad_l += (l[i] != kRefGrid[i]); }
    std::printf("(0) codebook: %d / 256 entries differ from the reference copy (device global), %d / 256 through the LDS staging\n", bad_g, bad_l);
    hf(d_g); hf(d_l);
    return (bad_g == 0 && bad_l == 0) ? 0 : 1;
}

// ------------------------------------------------------------------------------------------------ (1) the reference dequant
// engine/src/quant/dequant.cpp:364 (dequant_iq2_xxs), verbatim; ggml's dequantize_row_iq2_xxs is the same arithmetic:
// db = d * (0.5 + scale) * 0.25, y = db * grid[j] * (+-1).
static void dequant_iq2_xxs_ref(const block_iq2_xxs* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    uint32_t aux32[2];
    const uint8_t* aux8 = (const uint8_t*)aux32;
    for (int64_t i = 0; i < nb; i++) {
        const float d = __half2float(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(kRefGrid + aux8[l]);
                const uint8_t signs = kRefKSigns[(aux32[1] >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * grid[j] * (signs & kRefKMask[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

// The kernel's decode (LDS codebook + sign negate), scaled like the reference.  One wave covers 4 super-blocks with the kernel's
// own lane mapping (sub = lane & 7, super-block = lane >> 3), grid-strided; the first version launched 32 lanes with
// sub = threadIdx.x, so lanes 8..31 read past the block and overwrote the next block's output (lead's run 23.12.: 3608/4096
// differ, first at 256) - a test bug, the kernel was bitwise on every shape (gate 2).
__global__ void __launch_bounds__(32) test_dequant_kernel(const block_iq2_xxs* __restrict__ w, float* __restrict__ y, int n_blocks) {
    GLIMMER_IQ2_SHARED_ALIGN16(uint32_t, s_grid, kGridWords);
    iq2_stage_grid(s_grid, threadIdx.x, 32);
    iq2_sync_lds();
    const uint2* grid_lut = reinterpret_cast<const uint2*>(s_grid);
    const int sub = threadIdx.x & 7;
    for (int b = 4 * blockIdx.x + (threadIdx.x >> 3); b < n_blocks; b += gridDim.x * 4) {
        const block_iq2_xxs* bq = w + b;
        const SubWords sw = iq2_load_sub(bq, sub);               // the production 8-B load (no NT here: the test reads it once)
        const uint32_t dw = iq2_load_d(bq);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dw)));
        const float db = d * (0.5f + static_cast<float>(sw.q1 >> 28)) * 0.25f;
        const SubBlock sb = iq2_decode_sub(sw.q0, sw.q1, grid_lut);
        float* out = y + static_cast<size_t>(b) * 256 + 32 * sub;
        // g[2l] holds weights 8l..8l+3 (grid_pos.x), g[2l+1] weights 8l+4..8l+7 (grid_pos.y): the signed bytes the dot consumes
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lo = (sb.g[2 * l] >> (8 * j)) & 0xFF;
                const int hi = (sb.g[2 * l + 1] >> (8 * j)) & 0xFF;
                out[8 * l + j]     = db * static_cast<float>(static_cast<int8_t>(lo));
                out[8 * l + 4 + j] = db * static_cast<float>(static_cast<int8_t>(hi));
            }
        }
    }
}

static int gate_dequant() {
    constexpr int kBlocks = 16;
    std::vector<block_iq2_xxs> w(kBlocks);
    std::mt19937 rng(20261223);
    // 16 fp16 d values: both signs, tiny, large
    static const float dvals[16] = {0.5f, -1.0f, 2.5f, -0.001f, 65504.0f, -65504.0f, 1e-4f, 3.14159f, -7.0f, 0.25f, 1024.0f, -0.0625f, 1.0f, -1.5f, 0.1f, 10.0f};
    int slot = 0;
    for (int b = 0; b < kBlocks; ++b) {
        w[b].d = __float2half(dvals[b]);
        for (int s = 0; s < 8; ++s) {                       // sub-block s: q0 = 4 indices, q1 = 4 x 7-bit signs | scale << 28
            uint32_t q0 = 0, q1 = 0;
            for (int l = 0; l < 4; ++l) q0 |= (static_cast<uint32_t>((slot++) % 256) & 0xFFu) << (8 * l);   // every code twice
            const uint32_t scale = static_cast<uint32_t>((b * 8 + s) % 16);                                  // every scale 8 times
            for (int l = 0; l < 4; ++l) {
                uint32_t sg;
                switch ((b * 8 + s + l) % 5) {             // edge patterns interleaved with random ones
                    case 0: sg = 0x00; break;
                    case 1: sg = 0x7F; break;
                    case 2: sg = 0x55; break;
                    case 3: sg = 0x2A; break;
                    default: sg = rng() & 0x7F; break;
                }
                q1 |= sg << (7 * l);
            }
            q1 |= scale << 28;
            std::memcpy(&w[b].qs[4 * s], &q0, 4);
            std::memcpy(&w[b].qs[4 * s + 2], &q1, 4);
        }
    }
    std::vector<float> ref(kBlocks * 256);
    dequant_iq2_xxs_ref(w.data(), ref.data(), kBlocks * 256);
    block_iq2_xxs* d_w = nullptr; float* d_y = nullptr;
    CHECK_HIP(hipMalloc(&d_w, w.size() * 66));
    CHECK_HIP(hipMalloc(&d_y, ref.size() * 4));
    CHECK_HIP(hipMemcpy(d_w, w.data(), w.size() * 66, hipMemcpyHostToDevice));
    test_dequant_kernel<<<(kBlocks + 3) / 4, 32>>>(d_w, d_y, kBlocks);   // 4 super-blocks a wave, the kernel's mapping
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> got(ref.size());
    CHECK_HIP(hipMemcpy(got.data(), d_y, ref.size() * 4, hipMemcpyDeviceToHost));
    int bad = 0, bad_idx = -1;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a, b_; std::memcpy(&a, &got[i], 4); std::memcpy(&b_, &ref[i], 4);
        if (a != b_) { ++bad; if (bad_idx < 0) bad_idx = static_cast<int>(i); }
    }
    std::printf("(1) dequant: %d / %zu weights differ bit-for-bit from the CPU reference (256 codes x 2, 16 scales x 8, edge signs)%s%s\n",
                bad, ref.size(), bad ? ", first at " : "", bad ? (std::string(std::to_string(bad_idx)) + " (got " + std::to_string(got[bad_idx]) + " want " + std::to_string(ref[bad_idx]) + ")").c_str() : "");
    hf(d_w); hf(d_y);
    return bad == 0 ? 0 : 1;
}

// ------------------------------------------------------------------------------------------------ (2) mmvq parity
// Reference q8_1 (ggml quantize_row_q8_1): d = max|x| / 127, q = round(x / d), s = d * sum(q); the activation the kernel
// actually sees is (d_h, q) with d_h the fp16 d - the references below use exactly those.
static void quantize_q8_1_ref(const float* x, int n, std::vector<block_q8_1>& out) {
    out.resize(n / 32);
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[32 * b + j]));
        const float d = amax / 127.f;
        const __half dh = __float2half(d);
        const float df = __half2float(dh);
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            int q = df > 0.f ? static_cast<int>(std::lroundf(x[32 * b + j] / df)) : 0;
            q = std::max(-127, std::min(127, q));
            out[b].qs[j] = static_cast<int8_t>(q);
            sum += q;
        }
        const float s = __half2float(__float2half(df * static_cast<float>(sum)));
        const __half2 ds = __halves2half2(dh, __float2half(s));
        std::memcpy(&out[b].ds, &ds, 4);
        (void) s;
    }
}

// Random valid IQ2_XXS weights: indices uniform 0..255, 7-bit signs, 4-bit scale, fp16 d ~ U[0.001, 0.5] with either sign.
static void random_iq2_weights(std::vector<block_iq2_xxs>& w, std::mt19937& rng) {
    std::uniform_real_distribution<float> ud(0.001f, 0.5f);
    for (auto& b : w) {
        b.d = __float2half(ud(rng) * ((rng() & 1) ? 1.f : -1.f));
        for (int s = 0; s < 8; ++s) {
            uint32_t q0 = 0, q1 = 0;
            for (int l = 0; l < 4; ++l) { q0 |= (rng() & 0xFFu) << (8 * l); q1 |= (rng() & 0x7Fu) << (7 * l); }
            q1 |= (rng() & 0xFu) << 28;
            std::memcpy(&b.qs[4 * s], &q0, 4);
            std::memcpy(&b.qs[4 * s + 2], &q1, 4);
        }
    }
}

// (b) the kernel's arithmetic order on the CPU: one 32-weight sub-block's partial = fma(f32(dw) * f32(dx), sumi, acc) with
// sumi = (sum_j sdot4(g_j, u_j)) * ls / 8 (integers, so exact); per lane kbx = (lane >> 3) + 4j ascending; then the tree.
static float ref_kernel_order_row(const block_iq2_xxs* row, int n_kb, const block_q8_1* xq) {
    float lane_acc[32];
    for (int lane = 0; lane < 32; ++lane) {
        const int kb_off = lane >> 3, sub = lane & 7;
        float acc = 0.0f;
        for (int kbx = kb_off; kbx < n_kb; kbx += 4) {
            const block_iq2_xxs* bq = row + kbx;
            uint32_t q0, q1; std::memcpy(&q0, bq->qs + 4 * sub, 4); std::memcpy(&q1, bq->qs + 4 * sub + 2, 4);
            int sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint64_t ge = kRefGrid[(q0 >> (8 * l)) & 0xFFu];
                const uint8_t signs = kRefKSigns[(q1 >> (7 * l)) & 127];
                const int* u = reinterpret_cast<const int*>(xq[kbx * 8 + sub].qs);
                for (int h = 0; h < 2; ++h) {                 // g[2l + h] = weights 8l + 4h .. +3, paired with u[2l + h]
                    int g = 0;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t gb = (ge >> (8 * (4 * h + j))) & 0xFF;
                        g |= static_cast<uint32_t>(static_cast<uint8_t>(signs & kRefKMask[4 * h + j] ? -static_cast<int>(gb) : static_cast<int>(gb))) << (8 * j);   // uint8_t: a negative int8 must not sign-extend across the word
                    }
                    int dot = 0;
                    for (int j = 0; j < 4; ++j) {
                        const int8_t gb = static_cast<int8_t>((g >> (8 * j)) & 0xFF);
                        dot += gb * static_cast<int8_t>((u[2 * l + h] >> (8 * j)) & 0xFF);
                    }
                    sumi += dot;
                }
            }
            const int ls = static_cast<int>(q1 >> 27) | 1;
            sumi = (sumi * ls) / 8;
            const float dw = __half2float(bq->d);
            const float d = dw * __low2float(xq[kbx * 8 + sub].ds);   // exact: a product of two fp16 fits fp32
            acc = std::fmaf(d, static_cast<float>(sumi), acc);
        }
        lane_acc[lane] = acc;
    }
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = lane_acc[l] + lane_acc[l ^ 16];
    for (int o = 8; o > 0; o >>= 1) for (int l = 0; l < 32; ++l) v[l] = v[l] + v[l ^ o];
    return v[0];
}

// (a) FP64 references of the same quantity, both from the exact integer sub-block sums sumi (the dequantized int8 words x q8):
//       exact_trunc = sum over sub-blocks of (dw * d8) * trunc(sumi * ls / 8)  - the real value of the reference's own
//                     arithmetic (vec_dot_iq2_xxs_q8_1 truncates sumi * ls / 8 toward zero by definition, ggml's dot); the
//                     kernel's deviation from this is fp32 accumulation only -> the gate.
//       real_val    = sum over sub-blocks of (dw * d8) * sumi * ls / 8           - the true dot of the dequantized weights;
//                     the gap to it is the format's truncation (informational, ~3e-5 on random weights).
static void ref_fp64_row(const block_iq2_xxs* row, int n_kb, const block_q8_1* xq, double& exact_trunc, double& real_val) {
    exact_trunc = 0.0; real_val = 0.0;
    for (int kbx = 0; kbx < n_kb; ++kbx) {
        const block_iq2_xxs* bq = row + kbx;
        const float dw = __half2float(bq->d);
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t q0, q1; std::memcpy(&q0, bq->qs + 4 * sub, 4); std::memcpy(&q1, bq->qs + 4 * sub + 2, 4);
            const float d8 = __low2float(xq[kbx * 8 + sub].ds);
            const int* u = reinterpret_cast<const int*>(xq[kbx * 8 + sub].qs);
            long long sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint64_t ge = kRefGrid[(q0 >> (8 * l)) & 0xFFu];
                const uint8_t signs = kRefKSigns[(q1 >> (7 * l)) & 127];
                for (int h = 0; h < 2; ++h) {
                    for (int j = 0; j < 4; ++j) {
                        const int gb = signs & kRefKMask[4 * h + j] ? -static_cast<int>((ge >> (8 * (4 * h + j))) & 0xFF) : static_cast<int>((ge >> (8 * (4 * h + j))) & 0xFF);
                        sumi += static_cast<long long>(gb) * static_cast<int8_t>((u[2 * l + h] >> (8 * j)) & 0xFF);
                    }
                }
            }
            const int ls = static_cast<int>(q1 >> 27) | 1;
            const long long tr = (sumi * ls) / 8;                 // C: truncation toward zero, as the kernel's `/ 8`
            const double scale = static_cast<double>(dw) * static_cast<double>(d8);   // exact: a product of two fp16
            exact_trunc += scale * static_cast<double>(tr);
            real_val    += scale * (static_cast<double>(sumi) * ls / 8.0);
        }
    }
}

struct Shape { int K, N; const char* name; };

static int gate_mmvq(const std::vector<Shape>& shapes, const std::vector<int>& Ts) {
    int fail = 0;
    std::mt19937 rng(1234567);
    for (const auto& sh : shapes) {
        const int K = sh.K, N = sh.N, n_kb = K / 256;
        std::vector<block_iq2_xxs> w(static_cast<size_t>(N) * n_kb);
        random_iq2_weights(w, rng);
        block_iq2_xxs* d_w = nullptr; block_q8_1* d_x = nullptr; float* d_y = nullptr;
        CHECK_HIP(hipMalloc(&d_w, w.size() * 66));
        CHECK_HIP(hipMemcpy(d_w, w.data(), w.size() * 66, hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&d_x, static_cast<size_t>(16) * (K / 32) * 36));
        CHECK_HIP(hipMalloc(&d_y, static_cast<size_t>(16) * N * 4));
        // the activation: 16 columns of normal values, several magnitudes, one column all-zero (d = 0 -> the kernel must write 0)
        std::vector<float> x(static_cast<size_t>(16) * K);
        {
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int c = 0; c < 16; ++c) {
                const float mag = (c % 5 == 0) ? 1e-3f : (c % 5 == 1) ? 50.f : (c % 5 == 3) ? 0.f : 1.f;
                for (int k = 0; k < K; ++k) x[static_cast<size_t>(c) * K + k] = (c == 15) ? 0.f : nd(rng) * mag;
            }
        }
        std::vector<std::vector<block_q8_1>> xq(16);
        for (int c = 0; c < 16; ++c) quantize_q8_1_ref(x.data() + static_cast<size_t>(c) * K, K, xq[c]);
        {
            std::vector<uint8_t> flat(static_cast<size_t>(16) * (K / 32) * 36);
            for (int c = 0; c < 16; ++c) std::memcpy(flat.data() + static_cast<size_t>(c) * (K / 32) * 36, xq[c].data(), static_cast<size_t>(K / 32) * 36);
            CHECK_HIP(hipMemcpy(d_x, flat.data(), flat.size(), hipMemcpyHostToDevice));
        }
        // rows to check: all for small N, else the first/last 8 + 400 random (covers every NW = 1 / 4 block position)
        std::vector<int> rows;
        if (N <= 512) { rows.resize(N); for (int r = 0; r < N; ++r) rows[r] = r; }
        else {
            for (int r = 0; r < 8; ++r) { rows.push_back(r); rows.push_back(N - 1 - r); }
            std::uniform_int_distribution<int> rd(0, N - 1);
            for (int i = 0; i < 400; ++i) rows.push_back(rd(rng));
            std::sort(rows.begin(), rows.end()); rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        }
        std::printf("(2) %s  K=%d N=%d  rows checked %zu\n", sh.name, K, N, rows.size());
        for (int T : Ts) {
            CHECK_HIP(hipMemset(d_y, 0xFF, static_cast<size_t>(16) * N * 4));
            if (!launch_iq2xxs_mmvq(d_w, d_x, d_y, K, N, T, nullptr)) { std::printf("    T=%d: launcher refused the shape\n", T); ++fail; continue; }
            CHECK_HIP(hipGetLastError());
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> y(static_cast<size_t>(T) * N);
            CHECK_HIP(hipMemcpy(y.data(), d_y, y.size() * 4, hipMemcpyDeviceToHost));
            size_t bad_bits = 0, bad_bits_total = 0;
            double l1_err = 0.0, l1_ref = 0.0, worst_rel = 0.0, real_err = 0.0, real_ref = 0.0;
            for (int r : rows) {
                for (int c = 0; c < T; ++c) {
                    // the columns the engine would quantize: 0..T-1 of the 16 (the launcher takes the first T)
                    const float got = y[static_cast<size_t>(c) * N + r];
                    const float want = ref_kernel_order_row(w.data() + static_cast<size_t>(r) * n_kb, n_kb, xq[c].data());
                    uint32_t a, b_; std::memcpy(&a, &got, 4); std::memcpy(&b_, &want, 4);
                    ++bad_bits_total;
                    if (a != b_) ++bad_bits;
                    double r64 = 0.0, real_val = 0.0;
                    ref_fp64_row(w.data() + static_cast<size_t>(r) * n_kb, n_kb, xq[c].data(), r64, real_val);
                    const double e = std::fabs(static_cast<double>(got) - r64);
                    l1_err += e; l1_ref += std::fabs(r64);
                    real_err += std::fabs(static_cast<double>(got) - real_val); real_ref += std::fabs(real_val);
                    const double rel = e / (std::fabs(r64) + 1e-30);
                    worst_rel = std::max(worst_rel, rel);
                }
            }
            const double rel_l1 = l1_ref > 0.0 ? l1_err / l1_ref : 0.0;
            const bool ok = (bad_bits == 0) && (rel_l1 <= 1e-5);
            if (!ok) ++fail;
            std::printf("    T=%-2d bitwise vs kernel-order CPU emulation (= mmvq_multi<16> order + its v_fmac): %zu / %zu differ;  vs FP64 of the reference arithmetic: rel-L1 %.2e (worst row rel %.2e, gate 1e-5);  vs the true dequant dot: rel-L1 %.2e (the format's sumi*ls/8 truncation)  %s\n",
                        T, bad_bits, bad_bits_total, rel_l1, worst_rel, real_ref > 0.0 ? real_err / real_ref : 0.0, ok ? "PASS" : "FAIL");
        }
        hf(d_w); hf(d_x); hf(d_y);
    }
    return fail;
}

// ------------------------------------------------------------------------------------------------ (3) timing
static int bench_shapes(const std::vector<Shape>& shapes, int iters, int n_matrices, int T) {
    std::mt19937 rng(99);
    for (const auto& sh : shapes) {
        const int K = sh.K, N = sh.N, n_kb = K / 256;
        const size_t bytes_w = static_cast<size_t>(N) * n_kb * 66;
        std::vector<block_iq2_xxs*> d_ws;
        std::vector<block_iq2_xxs> host(static_cast<size_t>(N) * n_kb);
        random_iq2_weights(host, rng);
        for (int i = 0; i < n_matrices; ++i) {
            block_iq2_xxs* p = nullptr;
            CHECK_HIP(hipMalloc(&p, bytes_w));
            CHECK_HIP(hipMemcpy(p, host.data(), bytes_w, hipMemcpyHostToDevice));
            d_ws.push_back(p);
        }
        block_q8_1* d_x = nullptr; float* d_y = nullptr;
        CHECK_HIP(hipMalloc(&d_x, static_cast<size_t>(T) * (K / 32) * 36));
        CHECK_HIP(hipMalloc(&d_y, static_cast<size_t>(T) * N * 4));
        CHECK_HIP(hipMemset(d_x, 0x11, static_cast<size_t>(T) * (K / 32) * 36));
        hipEvent_t e0, e1; CHECK_HIP(hipEventCreate(&e0)); CHECK_HIP(hipEventCreate(&e1));
        // warm-up, then 200 iterations rotating over the matrices: every call streams from DRAM (6 x 32 MB >> 128 MiB IC)
        for (int i = 0; i < 3; ++i) launch_iq2xxs_mmvq(d_ws[i % n_matrices], d_x, d_y, K, N, T, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> ms;
        for (int i = 0; i < iters; ++i) {
            CHECK_HIP(hipEventRecord(e0));
            launch_iq2xxs_mmvq(d_ws[i % n_matrices], d_x, d_y, K, N, T, nullptr);
            CHECK_HIP(hipEventRecord(e1));
            CHECK_HIP(hipEventSynchronize(e1));
            float m = 0.f; CHECK_HIP(hipEventElapsedTime(&m, e0, e1));
            ms.push_back(m);
        }
        CHECK_HIP(hipDeviceSynchronize());
        std::sort(ms.begin(), ms.end());
        const double med = ms[ms.size() / 2], mn = ms[0];
        const double gbps_med = static_cast<double>(bytes_w) / (med * 1e6);
        const double gbps_min = static_cast<double>(bytes_w) / (mn * 1e6);
        const size_t blocks = static_cast<size_t>((N + 3) / 4);
        const size_t grid_bytes = blocks * 2048;
        const size_t act_bytes = static_cast<size_t>(T) * (K / 32) * 36;
        const double step_ms = 8.63e9 / (gbps_med * 1e9) * 1e3;
        std::printf("(3) %-10s K=%5d N=%5d T=%d  %5.1f MB weights  median %.4f ms (min %.4f)  = %.0f GB/s effective (min %.0f);  per call: codebook %zu KB, activation %zu KB;  8.63 GB step at this rate: %.1f ms = %.1f tok/s (weights only)\n",
                    sh.name, K, N, T, static_cast<double>(bytes_w) * 1e-6, med, mn, gbps_med, gbps_min, grid_bytes / 1024, act_bytes / 1024, step_ms, 1e3 / step_ms);
        he(e0); he(e1);
        for (auto* p : d_ws) hf(p);
        hf(d_x); hf(d_y);
    }
    return 0;
}

int main(int argc, char** argv) {
    const bool bench_only = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    int rc = 0;
    int hip_rc = 0; (void) hip_rc;
    if (!bench_only) {
        rc |= gate_grid();
        rc |= gate_dequant();
        // the Muse-Glimmer 1.5 30B IQ2_XXS shapes: gate/up, down, wo (all NW = 4), wk/wv (NW = 1, 256 rows)
        const std::vector<Shape> parity_shapes = {{6656, 19968, "gate/up"}, {19968, 6656, "down"}, {4096, 6656, "wo"}, {6656, 256, "wk/wv"}};
        rc |= gate_mmvq(parity_shapes, {1, 2, 3, 5, 8, 16});
    }
    // the lead's bench: a 32 MB matrix (K = 6656, N = 18648: 31,995,168 B), 6 copies, 200 iterations, T = 1
    rc |= bench_shapes({{6656, 18648, "32MB"}}, 200, 6, 1);
    // the real shapes at T = 1 and T = 16 (the DFlash-2 verify window), 6 copies, 50 iterations
    rc |= bench_shapes({{6656, 19968, "gate/up"}, {19968, 6656, "down"}, {4096, 6656, "wo"}, {6656, 256, "wk/wv"}}, 50, 6, 1);
    rc |= bench_shapes({{6656, 19968, "gate/up"}, {19968, 6656, "down"}}, 50, 6, 16);
    std::printf("%s (rc=%d)\n", rc == 0 ? "ALL GATES PASS" : "GATES FAILED", rc);
    return rc;
}
