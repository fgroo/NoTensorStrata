// tests/hip/nvfp4_rdna2.cpp - the gfx1030 NVFP4 decode helper on the real card (kernels/cuda/nvfp4_rdna2.cuh): every E2M1 pair
// and every E4M3FN scale bit-exact, the Wave32 Q.K micro-kernel numerically right against a scalar reference; its ISA
// (VGPR / SGPR / LDS / spill, v_perm_b32 and v_dot2c_f32_f16) is read off the compiled code object - see the ledger.
// Measured 08.12. on the RX 6800: E2M1 256/256, E4M3 254/254, 64/64 cells, worst rel 1.87e-5; VGPR 28, SGPR 18, LDS 0,
// spill 0, 4 v_perm_b32 + 4 v_dot2c_f32_f16 a cell.  It has no consumer in the engine yet: PR #7983 (--kv nvfp4) is the
// port this header is the decode half of.
// bit-exact, the Wave32 Q.K micro-kernel numerically right against a scalar reference, and its ISA audited.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>
#include "kernels/cuda/nvfp4_rdna2.cuh"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/qsa.hpp"
#include <algorithm>
#include <random>

using namespace strata::kernels::nvfp4;

__global__ void __launch_bounds__(32) test_tables_kernel(uint32_t* out_h2, float* out_e4m3) {
    const int tid = threadIdx.x;
    for (int b = tid; b < 256; b += 32) {
        out_h2[b] = nvfp4_nibbles_to_h2_u32(b, b >> 4);
        out_e4m3[b] = nvfp4_e4m3_to_f32(b);
    }
}

// Realistic Wave32 HD=256 Q.K micro-kernel to audit VGPR count, fdot2, v_perm_b32, and spill == 0.
__global__ void __launch_bounds__(32) audit_qsa_dot256_kernel(
    const __half2* __restrict__ q_ptr,      // [128] half2 (256 FP16)
    const uint32_t* __restrict__ k_words,   // [n_cells * 32] (1 word/lane)
    const uint8_t* __restrict__ k_scales,   // [n_cells * 16] (1 byte/2 lanes)
    int n_cells,
    float* __restrict__ scores_out) {
    const int lane = threadIdx.x;
    fp16x2_t q_h2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q_h2[i] = half2_to_fp16x2(q_ptr[lane * 4 + i]);

    for (int c = blockIdx.x; c < n_cells; c += gridDim.x) {
        const uint32_t kw = k_words[c * 32 + lane];
        const uint8_t  ks = k_scales[c * 16 + (lane >> 1)];
        float acc = nvfp4_dot8_fdot2(q_h2, kw, ks, 0.0f);
        // Wave32 butterfly reduction
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (lane == 0) scores_out[c] = acc;
    }
}

// Byte parity with the trainer's simulation (tools/df2train/kv_nvfp4.py): packed nibble pairs and group-16 UE4M3 scales
// written by Python, decoded here exactly as unpack_nvfp4_kv does there - value * scale in FP32, compared bit for bit.
__global__ void __launch_bounds__(32) unpack_pairs_kernel(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                                          float* __restrict__ out, int n_bytes) {
    for (int i = threadIdx.x + blockIdx.x * 32; i < n_bytes; i += gridDim.x * 32) {
        const __half2 h2 = nvfp4_unpack2_half2(packed[i]);
        const float sc = nvfp4_ue4m3_to_f32(scales[i >> 3]);           // 16 values a group = 8 bytes
        out[2 * i] = __low2float(h2) * sc;
        out[2 * i + 1] = __high2float(h2) * sc;
    }
}

static int byte_parity(const char* path) {
    // the file: uint32 n_bytes, uint32 n_groups, packed[n_bytes], scales[n_groups], float32 ref[2 * n_bytes]
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::printf("cannot open %s\n", path); return 2; }
    uint32_t n_bytes = 0, n_groups = 0;
    if (std::fread(&n_bytes, 4, 1, f) != 1 || std::fread(&n_groups, 4, 1, f) != 1 || n_groups != n_bytes / 8) { std::fclose(f); return 2; }
    std::vector<uint8_t> packed(n_bytes), scales(n_groups);
    std::vector<float> ref(2 * n_bytes);
    if (std::fread(packed.data(), 1, n_bytes, f) != n_bytes || std::fread(scales.data(), 1, n_groups, f) != n_groups ||
        std::fread(ref.data(), 4, 2 * n_bytes, f) != 2 * n_bytes) { std::fclose(f); return 2; }
    std::fclose(f);
    uint8_t *d_p = nullptr, *d_s = nullptr;
    float* d_out = nullptr;
    hipMalloc(&d_p, n_bytes); hipMalloc(&d_s, n_groups); hipMalloc(&d_out, 2 * n_bytes * 4);
    hipMemcpy(d_p, packed.data(), n_bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_s, scales.data(), n_groups, hipMemcpyHostToDevice);
    unpack_pairs_kernel<<<64, 32>>>(d_p, d_s, d_out, n_bytes);
    hipDeviceSynchronize();
    std::vector<float> got(2 * n_bytes);
    hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost);
    hipFree(d_p); hipFree(d_s); hipFree(d_out);
    int mism = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b; __builtin_memcpy(&a, &got[i], 4); __builtin_memcpy(&b, &ref[i], 4);
        if (a != b) ++mism;
    }
    std::printf("byte parity vs the Python simulation: %d / %u values differ (bit for bit)\n", mism, 2 * n_bytes);
    return mism == 0 ? 0 : 1;
}

static float e2m1(uint32_t nib) {                       // the scalar reference, from the standard's definition
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// ---------------------------------------------------------------------------
// The quantizer that writes the cache (kv_nvfp4.cu) against an INDEPENDENT reference: the nearest table entry with ties to
// even, never the bit arithmetic the device uses.  And the non-fused reader (kv_gather_nvfp4_step) against a CPU decode of the
// rows it wrote, with one block made non-resident (page -1): its values must come out zero (08.12., the review).
// ---------------------------------------------------------------------------
static float ref_ue4m3_val(int code) { const int e = (code >> 3) & 15, m = code & 7; return (e == 0) ? ldexpf(float(m), -9) : ldexpf(1.0f + float(m) / 8.0f, e - 7); }
static uint8_t ref_ue4m3_nearest(float s) {          // the nearest code, ties to even: the trainer's fallback method
    if (!(s > 0.0f)) return 0;
    if (s >= 448.0f) return 126;
    int best = 0; float best_d = std::fabs(s - ref_ue4m3_val(0));
    for (int c = 1; c <= 126; ++c) { float d = std::fabs(s - ref_ue4m3_val(c)); if (d < best_d || (d == best_d && (c & 1) == 0)) { best = c; best_d = d; } }
    return (uint8_t) best;
}
static uint32_t ref_e2m1_nearest(float x) {          // the nearest of the 16 codes, ties to even
    static const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = std::fabs(x); if (!(ax > 0.0f)) ax = 0.0f; if (ax > 6.0f) ax = 6.0f;
    int best = 0; float best_d = std::fabs(ax - mags[0]);
    for (int c = 1; c <= 7; ++c) { float d = std::fabs(ax - mags[c]); if (d < best_d || (d == best_d && (c & 1) == 0)) { best = c; best_d = d; } }
    return sign | (uint32_t) best;
}

int quantizer_and_gather_parity() {
    using namespace strata::kernels;
    const QsaShapes s = qsa_real_shapes();
    const int64_t T = 1024, H = s.n_head_kv, D = s.head_dim, PS = s.page_size;
    const int64_t pages = (T + PS - 1) / PS, row_b = (int64_t) kv_nvfp4_bytes_per_head((int) D);
    std::printf("quantizer parity: the real shapes (kv heads %lld, head_dim %lld, page %lld), %lld tokens, %lld B a row\n",
                (long long) H, (long long) D, (long long) PS, (long long) T, (long long) row_b);
    // inputs at several magnitudes, whole groups at zero (zero scales), values past the 448 clamp, sharp outliers in a group
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> K((size_t) T * H * D), V((size_t) T * H * D);
    for (int64_t t = 0; t < T; ++t) {
        const float mag = (t % 7 == 0) ? 1e-5f : (t % 7 == 1) ? 400.f : (t % 7 == 2) ? 0.03f : 1.5f;
        for (int64_t i = 0; i < H * D; ++i) {
            const size_t j = (size_t) t * H * D + i;
            K[j] = nd(rng) * mag;
            V[j] = (t % 11 == 0 && (i % D) < 16) ? 0.0f : nd(rng) * mag;
        }
    }
    float *dK = nullptr, *dV = nullptr; uint8_t *dKn = nullptr, *dVn = nullptr; int32_t* table = nullptr;
    hipMalloc(&dK, K.size() * 4); hipMalloc(&dV, V.size() * 4);
    hipMalloc(&dKn, (size_t) pages * PS * H * row_b); hipMalloc(&dVn, (size_t) pages * PS * H * row_b);
    hipMalloc(&table, pages * 4);
    hipMemset(dKn, 0xEE, (size_t) pages * PS * H * row_b); hipMemset(dVn, 0xEE, (size_t) pages * PS * H * row_b);
    hipMemcpy(dK, K.data(), K.size() * 4, hipMemcpyHostToDevice); hipMemcpy(dV, V.data(), V.size() * 4, hipMemcpyHostToDevice);
    {
        std::vector<int32_t> t((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) t[i] = (int32_t) i;
        hipMemcpy(table, t.data(), pages * 4, hipMemcpyHostToDevice);
    }
    kv_append_nvfp4(dKn, dVn, table, 0, T, dK, dV, s, nullptr, nullptr, nullptr);
    hipDeviceSynchronize();
    const size_t pool_b = (size_t) pages * PS * H * row_b;
    std::vector<uint8_t> Kn(pool_b), Vn(pool_b);
    hipMemcpy(Kn.data(), dKn, pool_b, hipMemcpyDeviceToHost); hipMemcpy(Vn.data(), dVn, pool_b, hipMemcpyDeviceToHost);
    std::vector<uint8_t> ref;
    auto ref_row = [&](const std::vector<float>& X, int64_t t, int64_t h) {
        ref.assign((size_t) row_b, 0);
        for (int g = 0; g < (int) D / 16; ++g) {
            float amax = 0.f;
            for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(X[(size_t) t * H * D + h * D + g * 16 + i]));
            const uint8_t su = ref_ue4m3_nearest(amax / 6.0f);
            ref[128 + g] = su;
            const float inv = su ? 1.0f / ref_ue4m3_val(su) : 0.0f;
            for (int i = 0; i < 16; ++i)
                ref[(g * 16 + i) / 2] |= (uint8_t) (ref_e2m1_nearest(X[(size_t) t * H * D + h * D + g * 16 + i] * inv) << (4 * ((g * 16 + i) & 1)));
        }
    };
    int64_t bad_rows = 0, bad_bytes = 0;
    for (int64_t t = 0; t < T; ++t) for (int64_t h = 0; h < H; ++h) {
        const int64_t row = ((t / PS) * H + h) * PS + (t % PS);
        bool same = true;
        const uint8_t* dk = Kn.data() + row * row_b; ref_row(K, t, h);
        for (int64_t b = 0; b < row_b; ++b) if (dk[b] != ref[b]) { ++bad_bytes; same = false; }
        const uint8_t* dv = Vn.data() + row * row_b; ref_row(V, t, h);
        for (int64_t b = 0; b < row_b; ++b) if (dv[b] != ref[b]) { ++bad_bytes; same = false; }
        if (!same) ++bad_rows;
    }
    std::printf("  quantizer: %lld of %lld K/V rows differ from the nearest-table reference (%lld bytes)\n",
                (long long) bad_rows, (long long) (2 * T * H), (long long) bad_bytes);
    // the gather: a selection of cells, one block of it made non-resident
    const int64_t n_ids = 40;
    std::vector<int32_t> ids, steps((size_t) kStepCount, 0);
    for (int64_t i = 0; i < n_ids; ++i) ids.push_back((int32_t) ((i * 97) % T));
    steps[kStepWidth] = (int32_t) n_ids;
    const int32_t dead_block = (int32_t) (ids[7] / PS);
    const int64_t dead_cells = std::count_if(ids.begin(), ids.end(), [&](int32_t c) { return c / PS == dead_block; });
    {
        std::vector<int32_t> t((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) t[i] = (int32_t) i;
        t[dead_block] = -1;
        hipMemcpy(table, t.data(), pages * 4, hipMemcpyHostToDevice);
    }
    int32_t *d_ids = nullptr, *d_steps = nullptr; uint16_t *dks = nullptr, *dvs = nullptr;
    hipMalloc(&d_ids, ids.size() * 4); hipMalloc(&d_steps, kStepCount * 4);
    hipMalloc(&dks, (size_t) n_ids * H * D * 2); hipMalloc(&dvs, (size_t) n_ids * H * D * 2);
    hipMemcpy(d_ids, ids.data(), ids.size() * 4, hipMemcpyHostToDevice); hipMemcpy(d_steps, steps.data(), kStepCount * 4, hipMemcpyHostToDevice);
    kv_gather_nvfp4_step(dKn, dVn, table, d_ids, d_steps, n_ids, s, dks, dvs, nullptr);
    hipDeviceSynchronize();
    std::vector<uint16_t> ks((size_t) n_ids * H * D), vs((size_t) n_ids * H * D);
    hipMemcpy(ks.data(), dks, ks.size() * 2, hipMemcpyDeviceToHost); hipMemcpy(vs.data(), dvs, vs.size() * 2, hipMemcpyDeviceToHost);
    int64_t bad_vals = 0, zeroed = 0, nonzero = 0;
    static const float e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    for (int64_t id = 0; id < n_ids; ++id) for (int64_t h = 0; h < H; ++h) for (int64_t d = 0; d < D; ++d) {
        const int64_t cell = ids[id];
        const size_t j = (size_t) id * H * D + h * D + d;
        float want_k = 0.f, want_v = 0.f;
        if (cell / PS != dead_block) {
            const int64_t row = ((cell / PS) * H + h) * PS + (cell % PS);
            const uint8_t* kr = Kn.data() + row * row_b; const uint8_t* vr = Vn.data() + row * row_b;
            want_k = e2m1[(kr[d / 2] >> (4 * (d & 1))) & 15] * ref_ue4m3_val(kr[128 + (d / 16)]);
            want_v = e2m1[(vr[d / 2] >> (4 * (d & 1))) & 15] * ref_ue4m3_val(vr[128 + (d / 16)]);
        }
        const __half hk = __float2half(want_k), hv = __float2half(want_v);
        if (ks[j] != *reinterpret_cast<const uint16_t*>(&hk) || vs[j] != *reinterpret_cast<const uint16_t*>(&hv)) ++bad_vals;
        if (cell / PS == dead_block) { if (ks[j] == 0 && vs[j] == 0) ++zeroed; } else if (ks[j] != 0) ++nonzero;
    }
    std::printf("  gather: %lld of %lld values differ from the CPU decode; the non-resident block's %lld cells: %lld of %lld values zero; %lld resident values non-zero\n",
                (long long) bad_vals, (long long) (2 * n_ids * H * D), (long long) dead_cells, (long long) zeroed, (long long) (dead_cells * H * D), (long long) nonzero);
    hipFree(dK); hipFree(dV); hipFree(dKn); hipFree(dVn); hipFree(table); hipFree(d_ids); hipFree(d_steps); hipFree(dks); hipFree(dvs);
    return (bad_bytes == 0 && bad_vals == 0 && zeroed == dead_cells * H * D) ? 0 : 1;   // one count a (head, dim): K and V both zero
}

int main(int argc, char** argv) {
    if (argc > 1) return byte_parity(argv[1]);
    uint32_t *d_h2 = nullptr, *d_kw = nullptr;
    float *d_e4 = nullptr, *d_scores = nullptr;
    __half2* d_q = nullptr;
    uint8_t* d_ks = nullptr;
    hipMalloc(&d_h2, 256 * sizeof(uint32_t));
    hipMalloc(&d_e4, 256 * sizeof(float));
    test_tables_kernel<<<1, 32>>>(d_h2, d_e4);
    hipDeviceSynchronize();

    uint32_t h_h2[256];
    float h_e4[256];
    hipMemcpy(h_h2, d_h2, sizeof(h_h2), hipMemcpyDeviceToHost);
    hipMemcpy(h_e4, d_e4, sizeof(h_e4), hipMemcpyDeviceToHost);

    static constexpr uint16_t kRefE2M1[16] = {
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
    };
    int e2m1_err = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t exp = uint32_t(kRefE2M1[b & 15]) | (uint32_t(kRefE2M1[b >> 4]) << 16);
        if (h_h2[b] != exp) ++e2m1_err;
    }

    int e4m3_err = 0;
    for (int u = 0; u < 256; ++u) {
        if ((u & 0x7F) == 0x7F) continue;  // skip E4M3FN NaN encodings (0x7F, 0xFF)
        const int s = (u >> 7) & 1, e = (u >> 3) & 15, m = u & 7;
        float ref = (e == 0) ? ldexpf(float(m), -9) : ldexpf(1.0f + float(m) / 8.0f, e - 7);
        if (s) ref = -ref;
        uint32_t got_u = 0, ref_u = 0;
        __builtin_memcpy(&got_u, &h_e4[u], 4);
        __builtin_memcpy(&ref_u, &ref, 4);
        if (got_u != ref_u) ++e4m3_err;
    }
    std::printf("E2M1 256/256 bit-exact errors : %d\n", e2m1_err);
    std::printf("E4M3 254/254 bit-exact errors : %d\n", e4m3_err);

    // the micro-kernel's numbers: random q (fp16), random packed K nibbles, random valid scales; a scalar reference
    // per cell: sum over 256 elements of q * e2m1(k) * ue4m3(scale[e / 16]), accumulated in double
    const int n_cells = 64;
    static __half2 h_q[128];
    static uint32_t h_kw[32 * n_cells];
    static uint8_t h_ks[16 * n_cells];
    std::srand(7);
    for (int i = 0; i < 128; ++i) {
        const float a = (std::rand() % 2001 - 1000) / 250.0f, b = (std::rand() % 2001 - 1000) / 250.0f;
        h_q[i] = __halves2half2(__float2half(a), __float2half(b));
    }
    for (int i = 0; i < 32 * n_cells; ++i) h_kw[i] = (uint32_t)std::rand() | ((uint32_t)std::rand() << 16);
    for (int i = 0; i < 16 * n_cells; ++i) h_ks[i] = uint8_t(std::rand() % 0x7F);
    hipMalloc(&d_q, sizeof(h_q));
    hipMalloc(&d_kw, sizeof(h_kw));
    hipMalloc(&d_ks, sizeof(h_ks));
    hipMalloc(&d_scores, n_cells * sizeof(float));
    hipMemcpy(d_q, h_q, sizeof(h_q), hipMemcpyHostToDevice);
    hipMemcpy(d_kw, h_kw, sizeof(h_kw), hipMemcpyHostToDevice);
    hipMemcpy(d_ks, h_ks, sizeof(h_ks), hipMemcpyHostToDevice);
    audit_qsa_dot256_kernel<<<8, 32>>>(d_q, d_kw, d_ks, n_cells, d_scores);
    hipDeviceSynchronize();
    static float h_scores[64];
    hipMemcpy(h_scores, d_scores, sizeof(h_scores), hipMemcpyDeviceToHost);
    double worst_rel = 0.0;
    int dot_err = 0;
    for (int c = 0; c < n_cells; ++c) {
        double ref = 0.0;
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t kw = h_kw[c * 32 + lane];
            const float sc = [&] {                       // ue4m3 of the lane's scale byte, in double
                const uint32_t u7 = h_ks[c * 16 + (lane >> 1)] & 0x7Fu;
                const int e = u7 >> 3, m = u7 & 7;
                return (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + m / 8.0, e - 7);
            }();
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (kw >> (8 * j)) & 0xFF;
                const float q0 = __low2float(h_q[lane * 4 + j]), q1 = __high2float(h_q[lane * 4 + j]);
                ref += double(q0) * e2m1(byte & 0xF) * sc + double(q1) * e2m1(byte >> 4) * sc;
            }
        }
        const double got = h_scores[c];
        const double rel = std::fabs(got - ref) / (std::fabs(ref) + 1e-6);
        if (rel > worst_rel) worst_rel = rel;
        if (rel > 2e-5) ++dot_err;                       // fp16 products, fp32 accumulate: well under this
    }
    std::printf("dot8 kernel vs scalar reference: %d / %d cells off, worst rel %.2e\n", dot_err, n_cells, worst_rel);

    hipFree(d_h2); hipFree(d_e4); hipFree(d_q); hipFree(d_kw); hipFree(d_ks); hipFree(d_scores);
    const int q = quantizer_and_gather_parity();
    return (e2m1_err == 0 && e4m3_err == 0 && dot_err == 0 && q == 0) ? 0 : 1;
}
