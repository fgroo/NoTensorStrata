// tests/hip/nvfp4_kdec_lean.cpp - the lean NVFP4 (E2M1) decode of kernels/cuda/nvfp4_kdec_lean.cuh against the scalar
// reference of tests/hip/nvfp4_rdna2.cpp (e2m1(), copied verbatim below): every code in every nibble position of a word
// over several backgrounds, all 256 bytes in every byte position, 10^7 random words verified on the host bit for bit, and
// a further 2^27 hashed words verified on the device against the same 16-entry table - for the lean decode, its runner-up,
// the rejected SWAR form, and the engine's nvfp4_unpack2_fp16x2 path (the baseline).  It also prints each decode kernel's
// code-object facts (hipFuncGetAttributes: VGPRs, LDS, local) and, with --bench, times the decode-only loops so the static
// VALU counts of docs/dev-log/attend-plan/H-L1k-decode.md can be checked against issue cost:
//     per 8 values (clang 24, -O3, gfx1030):  engine 33-34  |  kdec8_lean 12  |  kdec8_split_sign 20  |  kdec8_swar 34
// Written 22.12.2026 (0-GPU): compiled and linked, not run - every "mismatch" line must read 0 on the first run.
// Run: ./hip_nvfp4_kdec_lean [--bench]   (exit 0 = every variant bit-exact).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <hip/hip_runtime.h>
#include "kernels/cuda/nvfp4_kdec_lean.cuh"
#include "kernels/cuda/nvfp4_rdna2.cuh"

using namespace strata::kernels::nvfp4;
using namespace strata::kernels::nvfp4::kdec;

#define HIP_CHECK(expr) do { const hipError_t e_ = (expr); if (e_ != hipSuccess) { \
    std::printf("HIP error %s at %s:%d (%s)\n", hipGetErrorString(e_), __FILE__, __LINE__, #expr); std::exit(2); } } while (0)

// ---------------------------------------------------------------------------
// The scalar reference, verbatim from tests/hip/nvfp4_rdna2.cpp:93-98 (the standard's definition: 8 magnitudes, a sign).
// ---------------------------------------------------------------------------
static float e2m1(uint32_t nib) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}
// nvfp4_rdna2.cpp:240-243: the 16 exact fp16 bit patterns the decode must produce (code 8 = -0.0 = 0x8000).
static constexpr uint16_t kRefE2M1[16] = {
    0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
    0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
};

// ---------------------------------------------------------------------------
// The decoders under test.  VAR 0 = the engine path (4 x nvfp4_unpack2_fp16x2, spelled as qsa_prompt_attn_w32.cu:468-471
// spells it), 1 = kdec8_lean, 2 = kdec8_split_sign, 3 = kdec8_swar, 255 = null (the loop's own overhead).
// ---------------------------------------------------------------------------
template <int VAR>
__device__ __forceinline__ void decode_word(uint32_t w, uint32_t o[4]) {
    if constexpr (VAR == 255) {
        o[0] = o[1] = o[2] = o[3] = w;
    } else if constexpr (VAR == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const fp16x2_t h = nvfp4_unpack2_fp16x2(w >> (8 * j));
            __builtin_memcpy(&o[j], &h, 4);
        }
    } else {
        const Word8 r = (VAR == 1) ? kdec8_lean(w) : (VAR == 2) ? kdec8_split_sign(w) : kdec8_swar(w);
        o[0] = r.v[0]; o[1] = r.v[1]; o[2] = r.v[2]; o[3] = r.v[3];
    }
}

template <int VAR>
__global__ void __launch_bounds__(256) dec_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int n) {
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t o[4];
        decode_word<VAR>(in[i], o);
        out[4 * i + 0] = o[0]; out[4 * i + 1] = o[1]; out[4 * i + 2] = o[2]; out[4 * i + 3] = o[3];
    }
}

__constant__ uint16_t kDevE2M1[16];

// A 32-bit hash of the index: words no host has to upload.  The decode is checked on the device against kDevE2M1.
__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

template <int VAR>
__global__ void __launch_bounds__(256) check_hashed_kernel(int n, uint32_t seed, uint32_t* __restrict__ mism) {
    uint32_t bad = 0;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += gridDim.x * blockDim.x) {
        const uint32_t w = hash32((uint32_t) i ^ seed);
        uint32_t o[4];
        decode_word<VAR>(w, o);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bad += (o[j] & 0xFFFFu) != kDevE2M1[(w >> (8 * j)) & 15u];
            bad += (o[j] >> 16)       != kDevE2M1[(w >> (8 * j + 4)) & 15u];
        }
    }
    if (bad) atomicAdd(mism, bad);
}

// ---------------------------------------------------------------------------
// Host side: bits of element e of word w must be kRefE2M1[nibble e]; out[e >> 1], half (e & 1).
// ---------------------------------------------------------------------------
static int64_t verify(const char* name, const std::vector<uint32_t>& w, const std::vector<uint32_t>& out) {
    int64_t bad = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        for (int e = 0; e < 8; ++e) {
            const uint32_t got = (out[4 * i + (e >> 1)] >> (16 * (e & 1))) & 0xFFFFu;
            const uint32_t want = kRefE2M1[(w[i] >> (4 * e)) & 15u];
            if (got != want) {
                if (bad < 3) std::printf("  %s: word 0x%08x element %d: got 0x%04x want 0x%04x\n", name, w[i], e, got, want);
                ++bad;
            }
        }
    }
    return bad;
}

struct Bufs { uint32_t *in, *out, *mism; int n; };

static uint32_t hash32_host(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

// One variant: host-verified words, device-verified hashed words, code-object facts, optional timing.
template <int VAR>
static int run_variant(const char* name, const Bufs& b, const std::vector<uint32_t>& words, std::vector<uint32_t>& out,
                       int n_hashed, bool bench, double* ms_per_pass) {
    hipFuncAttributes a{};
    HIP_CHECK(hipFuncGetAttributes(&a, (const void*) dec_kernel<VAR>));
    std::printf("%-11s hipFuncGetAttributes: regs (VGPR) %3d, LDS %u B, local (spill) %u B - ", name, a.numRegs,
                (unsigned) a.sharedSizeBytes, (unsigned) a.localSizeBytes);
    if (VAR != 255) {
        HIP_CHECK(hipMemset(b.out, 0, (size_t) b.n * 16));
        dec_kernel<VAR><<<1024, 256>>>(b.in, b.out, b.n);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipMemcpy(out.data(), b.out, (size_t) b.n * 16, hipMemcpyDeviceToHost));
        const int64_t bad = verify(name, words, out);
        HIP_CHECK(hipMemset(b.mism, 0, 4));
        uint32_t mism = 0;
        check_hashed_kernel<VAR><<<2048, 256>>>(n_hashed, 0xA5A5A5A5u, b.mism);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipMemcpy(&mism, b.mism, 4, hipMemcpyDeviceToHost));
        std::printf(" host words %d: %lld mismatches; hashed %d: %u mismatches\n", b.n, (long long) bad, n_hashed, mism);
        if (bad || mism) return 1;
    } else {
        std::printf("(overhead reference)\n");
    }
    if (bench && ms_per_pass) {
        const int n_b = 1 << 22;                      // 4M words a pass, resident in L2/Infinity Cache territory
        const int passes = 16;
        std::vector<uint32_t> bw((size_t) n_b);
        for (int i = 0; i < n_b; ++i) bw[i] = hash32_host((uint32_t) i * 2654435761u);
        uint32_t* d_bw = nullptr; uint32_t* d_bo = nullptr;
        HIP_CHECK(hipMalloc(&d_bw, (size_t) n_b * 4)); HIP_CHECK(hipMalloc(&d_bo, (size_t) n_b * 16));
        HIP_CHECK(hipMemcpy(d_bw, bw.data(), (size_t) n_b * 4, hipMemcpyHostToDevice));
        dec_kernel<VAR><<<1024, 256>>>(d_bw, d_bo, n_b);            // warm
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t t0, t1; HIP_CHECK(hipEventCreate(&t0)); HIP_CHECK(hipEventCreate(&t1));
        HIP_CHECK(hipEventRecord(t0));
        for (int p = 0; p < passes; ++p) dec_kernel<VAR><<<1024, 256>>>(d_bw, d_bo, n_b);
        HIP_CHECK(hipEventRecord(t1)); HIP_CHECK(hipEventSynchronize(t1));
        float msf = 0.f;
        HIP_CHECK(hipEventElapsedTime(&msf, t0, t1));
        *ms_per_pass = msf;
        *ms_per_pass /= passes;
        HIP_CHECK(hipEventDestroy(t0)); HIP_CHECK(hipEventDestroy(t1));
        HIP_CHECK(hipFree(d_bw)); HIP_CHECK(hipFree(d_bo));
    }
    return 0;
}

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int failures = 0;

    // 0. the reference: the scalar e2m1() rounded to fp16 must be the engine's table, all 16 codes (ties the table to the definition)
    int ref_err = 0;
    for (int c = 0; c < 16; ++c) {
        const __half h = __float2half(e2m1((uint32_t) c));
        uint16_t u; __builtin_memcpy(&u, &h, 2);
        if (u != kRefE2M1[c]) ++ref_err;
    }
    std::printf("reference: e2m1() -> fp16 equals kRefE2M1 for %d/16 codes\n", 16 - ref_err);
    failures += ref_err != 0;

    // 1. the structured words: all 256 bytes in each of the 4 byte positions over 8 backgrounds (every code in every nibble
    //    position, with both signs of every neighbour), plus the lone-code words (one code, the rest 0 and the rest 0xF).
    std::vector<uint32_t> words;
    static const uint32_t bg[8] = {0x00000000u, 0xFFFFFFFFu, 0x55555555u, 0xAAAAAAAAu, 0x69696969u, 0x96969696u, 0x12345678u, 0x76543210u};
    for (uint32_t by = 0; by < 256; ++by)
        for (int pos = 0; pos < 4; ++pos)
            for (int g = 0; g < 8; ++g)
                words.push_back((bg[g] & ~(0xFFu << (8 * pos))) | (by << (8 * pos)));
    for (uint32_t c = 0; c < 16; ++c)
        for (int pos = 0; pos < 8; ++pos) {
            words.push_back(c << (4 * pos));
            words.push_back((c << (4 * pos)) | ~(0xFu << (4 * pos)));
        }
    const int n_struct = (int) words.size();
    // 2. the random words: 10^7 + 1 of them, xorshift64*; the host verifies every element of every variant
    const int n_rand = 10'000'001;
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < n_rand; ++i) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        words.push_back((uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 32));
    }
    const int n = (int) words.size();
    std::vector<uint32_t> out((size_t) 4 * n);
    Bufs b{nullptr, nullptr, nullptr, n};
    HIP_CHECK(hipMalloc(&b.in, (size_t) n * 4));
    HIP_CHECK(hipMalloc(&b.out, (size_t) n * 16));
    HIP_CHECK(hipMalloc(&b.mism, 4));
    HIP_CHECK(hipMemcpy(b.in, words.data(), (size_t) n * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpyToSymbol(kDevE2M1, kRefE2M1, sizeof(kRefE2M1)));

    const int n_hashed = 1 << 27;                     // 2^27 words = 1.07e9 values a variant, checked on the device
    std::printf("words: %d structured + %d random (host-verified, every element); then %d hashed words a variant (device-verified)\n",
                n_struct, n_rand, n_hashed);
    std::printf("static VALU per 8 values (clang 24 -O3 gfx1030, H-L1k-decode.md): engine 33-34, lean 12, split_sign 20, swar 34\n");
    double ms[5] = {0, 0, 0, 0, 0};
    failures += run_variant<1>("lean", b, words, out, n_hashed, bench, &ms[1]);
    failures += run_variant<2>("split_sign", b, words, out, n_hashed, bench, &ms[2]);
    failures += run_variant<3>("swar", b, words, out, n_hashed, bench, &ms[3]);
    failures += run_variant<0>("engine", b, words, out, n_hashed, bench, &ms[0]);
    failures += run_variant<255>("null", b, words, out, n_hashed, bench, &ms[4]);
    if (bench) {
        std::printf("decode-only loops, %d words a pass, 16 passes (ms a pass; the decode's own cost is the difference to null):\n", 1 << 22);
        const char* nm[5] = {"engine", "lean", "split_sign", "swar", "null"};
        for (int i = 0; i < 5; ++i) std::printf("  %-11s %8.4f ms\n", nm[i], ms[i]);
        std::printf("  (engine - null) / (lean - null) = the decode's issue-cost ratio (static expectation 33-34 / 12 = 2.75-2.8)\n");
    }
    HIP_CHECK(hipFree(b.in)); HIP_CHECK(hipFree(b.out)); HIP_CHECK(hipFree(b.mism));
    std::printf("%s\n", failures == 0 ? "nvfp4_kdec_lean: all variants bit-exact" : "nvfp4_kdec_lean: FAILURES");
    return failures == 0 ? 0 : 1;
}
