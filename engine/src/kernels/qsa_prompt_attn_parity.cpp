// src/kernels/qsa_prompt_attn_parity.cpp - perf-review D-1: the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//   2. the new and old outputs agree to a relative 1e-4 of the output scale;
// then times both over a prompt chunk (the old one in batches of 32, as prefill.cpp calls it).
// HIP builds (S6): the same checks for the RDNA4 matrix-core kernel (STRATA_HIP_WMMA), skipped (77) off gfx11 / gfx12;
// on a wave32 gfx10 part they cover the FP32 kernel of qsa_prompt_attn_w32.cu (FP16 KV; STRATA_NO_WAVE32_PATTN=1
// makes qsa_prompt_attn_batch refuse, and the test FAIL: the kernel it came for did not run).
// Decode-only mode (J, 22.12.): QA_DEC_ONLY=1 runs the DECODE kernel alone (qsa_decode_attn_batch in batches of 32 - the
// path of attn_chunk_kernel_pre75<4,8,true> behind STRATA_DEC_KDEC): the prefill kernel is neither run nor timed and none
// of its buffers are allocated; still the FP64 reference, the timing (QA_DEC_REPS, default reps) and the decode output's
// own cross-binary gate QA_SAVE_OLD / QA_REF_OLD (<prefix>.f<fmt>-<ctx>-<nq>; max|o - baseline_old| <= 1e-4 * output
// scale, "vs baseline old-binary"; these two also apply in the normal mode).
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_nvfp4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

// NVFP4-G16 KV (kv_nvfp4.hpp): a 144-byte row per (cell, kv_head) at head_dim 256 - 128 B of packed E2M1 nibbles (low =
// even element, high = odd) and 16 B of UE4M3FN scales, one per 16 values. The host quantizer below is the INDEPENDENT
// reference of engine/tests/hip/nvfp4_rdna2.cpp (the nearest table entry, ties to even; never the device's bit arithmetic).
float e2m1_val(uint32_t nib) {   // the standard's definition
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}
float ue4m3_val(int code) { const int e = (code >> 3) & 15, m = code & 7; return (e == 0) ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, e - 7); }
uint8_t ue4m3_nearest(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 126;
    int best = 0; float best_d = std::fabs(x - ue4m3_val(0));
    for (int c = 1; c <= 126; ++c) { float d = std::fabs(x - ue4m3_val(c)); if (d < best_d || (d == best_d && (c & 1) == 0)) { best = c; best_d = d; } }
    return (uint8_t) best;
}
uint32_t e2m1_nearest(float x) {
    static const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = std::fabs(x); if (!(ax > 0.0f)) ax = 0.0f; if (ax > 6.0f) ax = 6.0f;
    int best = 0; float best_d = std::fabs(ax - mags[0]);
    for (int c = 1; c <= 7; ++c) { float d = std::fabs(ax - mags[c]); if (d < best_d || (d == best_d && (c & 1) == 0)) { best = c; best_d = d; } }
    return sign | (uint32_t) best;
}
// one row: head_dim fp16 values -> 144 B; the exact round-to-nearest-even the cache writer uses (amax / 6 as the scale)
void nvfp4_quantize_row(const uint16_t* src, int64_t hd, uint8_t* dst) {
    std::memset(dst, 0, (size_t) (hd / 2 + hd / k::KV_NVFP4_GROUP));
    for (int64_t g = 0; g < hd / k::KV_NVFP4_GROUP; ++g) {
        float amax = 0.f;
        for (int j = 0; j < k::KV_NVFP4_GROUP; ++j) amax = std::max(amax, std::fabs(h2f(src[g * k::KV_NVFP4_GROUP + j])));
        const uint8_t sc = ue4m3_nearest(amax / 6.0f);
        const float sf = ue4m3_val(sc);
        dst[hd / 2 + g] = sc;
        for (int j = 0; j < k::KV_NVFP4_GROUP; ++j) {
            const uint32_t nib = sf > 0.f ? e2m1_nearest(h2f(src[g * k::KV_NVFP4_GROUP + j]) / sf) : 0u;
            dst[(g * k::KV_NVFP4_GROUP + j) / 2] |= (uint8_t) (nib << (4 * ((g * k::KV_NVFP4_GROUP + j) & 1)));
        }
    }
}
// the row's value d: E2M1 nibble x the group's UE4M3FN scale, exact
double nvfp4_decode(const uint8_t* row, int64_t hd, int64_t d) {
    const uint8_t b = row[d / 2];
    const uint32_t nib = (d & 1) ? (b >> 4) : (b & 0x0F);
    return (double) e2m1_val(nib) * (double) ue4m3_val(row[hd / 2 + d / k::KV_NVFP4_GROUP]);
}

int run(int fmt, int64_t ctx, int64_t nq, int reps) {   // fmt 1 int8, 0 fp16, 2 q4_0
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (fmt == 2) {   // mode 4 (Q4_0 KV) runs on sm_80 and newer only: below that the dispatcher keeps the old kernel
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        if (major < 8) {
            std::printf("SKIP q4_0 ctx %lld: the tensor-core kernel takes Q4_0 KV on sm_80+ only (this device: sm_%d)\n",
                        (long long) ctx, major);
            return 0;
        }
    }
#endif
    k::QsaShapes s = k::qsa_real_shapes();
    // QA_NH=<heads>: the attention heads of the model under test. The compiled geometry is Flash-Next's 24 / 2 / 256; the
    // Qwen4-35B-A3B serve (the live kernel) is 16 / 2 / 256 -> G = 8. The kernels take the shapes at runtime.
    if (const char* nh = std::getenv("QA_NH")) s.n_head = std::atoll(nh);
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    std::printf("shapes: %lld heads / %lld KV heads, head_dim %lld, page %lld (G = %lld)%s\n", (long long) NH, (long long) NKV, (long long) HD, (long long) PS, (long long) (NH / NKV), std::getenv("QA_NH") ? " - QA_NH" : " - the compiled geometry");
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0: 8 blocks of {fp16 d, 16 code bytes} per row (kv_q4.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {   // fp16 (fmt 0), and the source of the nvfp4 pool (fmt 3): fp16 values quantized row by row
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<uint8_t> kn, vn;   // nvfp4: 144 B per row (head_dim 256)
    if (fmt == 3) {
        const int64_t rb = (int64_t) k::kv_nvfp4_bytes_per_head((int) HD);
        kn.resize((size_t) (rows * rb)); vn.resize((size_t) (rows * rb));
        for (int64_t r = 0; r < rows; ++r) {
            nvfp4_quantize_row(kh.data() + r * HD, HD, kn.data() + r * rb);
            nvfp4_quantize_row(vh.data() + r * HD, HD, vn.data() + r * rb);
        }
    }
    // QA_FDOT2=1: the live FP16-dot kernels (STRATA_W32_FDOT2 routes qsa_prompt_attn_batch to prompt_attn_w32_fdot2_kernel;
    // set by main). They round q and the softmax weights to fp16 for v_dot2c_f32_f16 - the "same-rounded" reference below
    // rounds at the same points, and that is the gate; the plain-FP64 error is reported, not gated.
    const bool fd = std::getenv("QA_FDOT2") != nullptr;
    // QA_DEC_ONLY=1 (J): the decode kernel alone - the prefill ("new") kernel is neither run nor timed, its device and host
    // buffers are not allocated (a decode-only A/B is not perturbed by them); still run: the decode batch kernel (old_run,
    // batches of 32), the FP64 reference of its output, its own cross-binary gate (QA_SAVE_OLD / QA_REF_OLD, below) and its
    // timing (QA_DEC_REPS timed passes after 3 warm-up passes, hipEvent elapsed).  Any value but "0" switches it on.
    const bool dec_only = [] { const char* v = std::getenv("QA_DEC_ONLY"); return v != nullptr && std::strcmp(v, "0") != 0; }();
    // QA_DEC_REPS=<n>: the timed passes of the decode-only timing (default: reps).  Read only when QA_DEC_ONLY is set.
    const int dec_reps = std::getenv("QA_DEC_REPS") ? std::max(1, std::atoi(std::getenv("QA_DEC_REPS"))) : std::max(1, reps);
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    // QA_SAME=1 (S23 probe): every query reads the same first-w cells - the best case of any K/V sharing between queries
    // (all loads hit the caches); QA_SAME=2: query i reads a window of w cells at i / 4 * 64 (neighbours share ~90%)
    if (const char* sm = std::getenv("QA_SAME")) {
        const int mode = std::atoi(sm);
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[i * k::kStepCount + k::kStepWidth], nkv = ctx - nq + i + 1;
            if (w == nkv) continue;
            if (mode == 3 || mode == 4) {   // 3: w random cells per query (no overlap beyond chance); 4: a 4-query group shares
                // one random set of w - 512 cells (the union of 4 queries = 1x), the last 512 cells recent
                std::mt19937 r3((unsigned) (mode == 3 ? i : i / 4) * 2654435761u + 7);
                std::vector<int32_t> all((size_t) (nkv - 512));
                for (int64_t c = 0; c < nkv - 512; ++c) all[c] = (int32_t) c;
                std::shuffle(all.begin(), all.end(), r3);
                std::vector<int32_t> v(all.begin(), all.begin() + (w - 512));
                for (int64_t c = nkv - 512; c < nkv; ++c) v.push_back((int32_t) c);
                std::sort(v.begin(), v.end());
                std::copy(v.begin(), v.end(), ids.data() + i * cap);
                continue;
            }
            const int64_t base = mode == 1 ? 0 : std::min<int64_t>(i / 4 * 64, nkv - w);
            for (int64_t c = 0; c < w; ++c) ids[i * cap + c] = (int32_t) (base + c);
        }
    }
    // QA_DUMP=<file> QA_LAYER=n (S23 probe): the engine's own selections (STRATA_QSA_DUMP records {layer, pos0, T, cap} +
    // T*cap cells): the last record of that layer, whose T must be nq and pos0 + T ctx
    if (const char* df = std::getenv("QA_DUMP")) {
        const int want = std::getenv("QA_LAYER") ? std::atoi(std::getenv("QA_LAYER")) : 3;
        std::FILE* f = std::fopen(df, "rb");
        if (!f) { std::fprintf(stderr, "QA_DUMP: cannot open\n"); std::exit(2); }
        int32_t h[4];
        long at = -1;
        while (std::fread(h, 4, 4, f) == 4) {
            const long data = std::ftell(f);
            if (h[0] == want && h[2] == nq && h[1] + h[2] == ctx && h[3] == cap) at = data;
            std::fseek(f, (long) h[2] * h[3] * 4, SEEK_CUR);
        }
        if (at < 0) { std::fprintf(stderr, "QA_DUMP: no record for layer %d, T %lld, ctx %lld\n", want, (long long) nq, (long long) ctx); std::exit(2); }
        std::fseek(f, at, SEEK_SET);
        if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) std::exit(2);
        std::fclose(f);
        for (int grp : {2, 4, 8, 16}) {   // the union of `grp` neighbouring queries' cells against grp x the width
            double su = 0, sw = 0;
            for (int64_t i0 = 0; i0 + grp <= nq; i0 += grp * 16) {
                std::vector<int32_t> u;
                for (int g2 = 0; g2 < grp; ++g2) {
                    const int64_t w = steps[(i0 + g2) * k::kStepCount + k::kStepWidth];
                    u.insert(u.end(), ids.begin() + (i0 + g2) * cap, ids.begin() + (i0 + g2) * cap + w);
                    sw += (double) w;
                }
                std::sort(u.begin(), u.end());
                su += (double) (std::unique(u.begin(), u.end()) - u.begin());
            }
            std::printf("QA_DUMP overlap: %d-query groups read %.2fx the cells of one query (%.1f%% of %d x)\n", grp,
                        su * grp / sw, 100.0 * su / sw, grp);
        }
    }
    k::QsaAttnPools pl;
    if (fmt == 2) { pl.k_q4 = up(k4); pl.v_q4 = up(v4); }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else if (fmt == 3) { pl.k_nvfp4 = up(kn); pl.v_nvfp4 = up(vn); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    const int64_t rb = (int64_t) k::kv_nvfp4_bytes_per_head((int) HD);
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    if (!dec_only) ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");   // the prefill kernel's output: not allocated in decode-only mode
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    // int8 KV: v2 here, and the opt-in INT8-MMA kernel (STRATA_PROMPT_ATTN_IMMA) checked and timed below beside it
    if (fmt == 1 && !dec_only) k::qsa_prompt_attn_set_imma(0);
    auto new_run = [&]() {
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
            std::exit(2);
        }
    };
    float* d_im = nullptr;
    if (!dec_only) ck(cudaMalloc(&d_im, nq * NH * HD * 4), "malloc");
    auto imma_run = [&]() {
        k::qsa_prompt_attn_set_imma(1);
        const bool ok = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_im, nq, nullptr);
        k::qsa_prompt_attn_set_imma(0);
        if (!ok) { std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools (imma)\n"); std::exit(2); }
    };
    old_run();
    if (!dec_only) { new_run(); if (fmt == 1) imma_run(); }   // decode-only: the prefill kernel never runs
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(dec_only ? 0 : o.size()), im(fmt == 1 && !dec_only ? o.size() : 0);
    if (fmt == 1 && !dec_only) ck(cudaMemcpy(im.data(), d_im, im.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    if (!dec_only) ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    // QA_SAVE=<file>: the new kernel's output (nq * NH * HD floats) for a cross-binary comparison; QA_REF=<file>: the same
    // output of a baseline binary (the kernel as shipped). The gate for a rewrite that must keep the kernel's own arithmetic:
    // a faithful re-planning differs only by accumulation order (~1e-6 of scale); the step-exact FP64 model of the same
    // rounding points sits 5.5e-5..1e-4 of scale away (measured 22.12.), so the model cannot gate tighter than that.
    double diff_ref = 0; bool have_ref = false;
    // the files are per shape: <QA_SAVE|QA_REF>.f<fmt>-<ctx>-<nq> (a run of the binary covers several shapes)
    char shape_suf[64]; std::snprintf(shape_suf, sizeof shape_suf, ".f%d-%lld-%lld", fmt, (long long) ctx, (long long) nq);
    if (dec_only && (std::getenv("QA_SAVE") || std::getenv("QA_REF")))
        std::fprintf(stderr, "QA_SAVE / QA_REF: ignored - the prefill kernel did not run (QA_DEC_ONLY); the decode output is QA_SAVE_OLD / QA_REF_OLD\n");
    if (const char* sf = std::getenv("QA_SAVE")) { if (!dec_only) { std::string fn = std::string(sf) + shape_suf; std::FILE* f = std::fopen(fn.c_str(), "wb"); if (f) { std::fwrite(nw.data(), 4, nw.size(), f); std::fclose(f); } else std::fprintf(stderr, "QA_SAVE: cannot open %s\n", fn.c_str()); } }
    if (const char* rf = std::getenv("QA_REF")) { if (!dec_only) {
        std::string fn = std::string(rf) + shape_suf; std::FILE* f = std::fopen(fn.c_str(), "rb"); std::vector<float> ref(nw.size());
        if (f && std::fread(ref.data(), 4, ref.size(), f) == ref.size()) { std::fclose(f); have_ref = true;
            for (size_t j = 0; j < nw.size(); ++j) diff_ref = std::max(diff_ref, std::fabs((double) nw[j] - ref[j])); }
        else { std::fprintf(stderr, "QA_REF: cannot read %s (%zu floats)\n", fn.c_str(), nw.size()); std::exit(2); }
    } }
    // QA_SAVE_OLD=<prefix> / QA_REF_OLD=<prefix> (J): the same for the DECODE kernel's output `o` (the batch kernel's, the
    // path behind STRATA_DEC_KDEC): <prefix>.f<fmt>-<ctx>-<nq>, max|o - baseline_old| <= 1e-4 * output scale folded into
    // ok, printed as "vs baseline old-binary".  The decode kernel is deterministic: the same binary against its own saved
    // output reads exactly 0, so a faithful rewrite gates at 0 too (a changed accumulation order reads ~1e-6 of scale).
    double diff_ref_old = 0; bool have_ref_old = false;
    if (const char* sf = std::getenv("QA_SAVE_OLD")) { std::string fn = std::string(sf) + shape_suf; std::FILE* f = std::fopen(fn.c_str(), "wb"); if (f) { std::fwrite(o.data(), 4, o.size(), f); std::fclose(f); } else std::fprintf(stderr, "QA_SAVE_OLD: cannot open %s\n", fn.c_str()); }
    if (const char* rf = std::getenv("QA_REF_OLD")) {
        std::string fn = std::string(rf) + shape_suf; std::FILE* f = std::fopen(fn.c_str(), "rb"); std::vector<float> ref(o.size());
        if (f && std::fread(ref.data(), 4, ref.size(), f) == ref.size()) { std::fclose(f); have_ref_old = true;
            for (size_t j = 0; j < o.size(); ++j) diff_ref_old = std::max(diff_ref_old, std::fabs((double) o[j] - ref[j])); }
        else { std::fprintf(stderr, "QA_REF_OLD: cannot read %s (%zu floats)\n", fn.c_str(), ref.size()); std::exit(2); }
    }
    // 1. FP64 reference on a sample of queries (and, in fdot2 mode, the same-rounded one: q and the softmax weights to fp16)
    double err_old = 0, err_new = 0, err_im = 0, ref_scale = 0, err_new_r = 0;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 3 ? nvfp4_decode(kn.data() + row * rb, HD, d)
                                      : fmt == 2 ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 3 ? nvfp4_decode(vn.data() + row * rb, HD, d)
                                      : fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                if (!dec_only) err_new = std::max(err_new, std::fabs(nw[at] - r));
                if (fmt == 1 && !dec_only) err_im = std::max(err_im, std::fabs(im[at] - r));
            }
            if (fd && !dec_only) {   // same-rounded, step for step as the kernel (qsa_prompt_attn_w32.cu: qsa_prompt_attn_w32_fdot2_kernel):
                // q -> fp16 RN (qf), scores in f32, per 256-cell step (CSC = 8 waves x 32 lanes, the sorted selection in
                // order): mn = max(m_running, step max), the accumulators *= exp(m_old - mn), e = exp(s - mn) unrounded into l,
                // e rounded to fp16 for the P*V products, V exact fp16 - so the reference differs from the kernel only by
                // the kernel's f32 accumulation order and its __expf (<= 2 ulp).
                std::vector<double> sco((size_t) w), kd((size_t) w);
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    double a = 0;
                    for (int64_t d = 0; d < HD; ++d) {
                        const double kv = fmt == 3 ? nvfp4_decode(kn.data() + row * rb, HD, d)
                                          : fmt == 2 ? q4v(k4, row, d)
                                          : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                        a += (double) h2f(f2h(q[(i * NH + h) * HD + d])) * kv;
                    }
                    sco[c] = a / 16.0;
                    kd[c] = (double) row;
                }
                std::vector<double> acc((size_t) HD, 0.0);
                double l = 0.0, m_old = -std::numeric_limits<double>::infinity();
                const int64_t CSC = 256;   // NWT * CSP of the kernel: cells per step
                for (int64_t st = 0; st * CSC < w; ++st) {
                    const int64_t c0 = st * CSC, c1 = std::min(w, c0 + CSC);
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int64_t c = c0; c < c1; ++c) mx = std::max(mx, sco[c]);
                    const double mn = std::max(m_old, mx);
                    const double alpha = m_old == -std::numeric_limits<double>::infinity() ? 0.0 : std::exp(m_old - mn);
                    for (auto& x : acc) x *= alpha;
                    l *= alpha;
                    for (int64_t c = c0; c < c1; ++c) {
                        const double e = std::exp(sco[c] - mn);
                        l += e;
                        const int64_t row = (int64_t) kd[c];
                        const float e16 = h2f(f2h((float) e));
                        for (int64_t d = 0; d < HD; ++d) {
                            const double vv = fmt == 3 ? nvfp4_decode(vn.data() + row * rb, HD, d)
                                              : fmt == 2 ? q4v(v4, row, d)
                                              : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                            acc[d] += (double) e16 * vv;
                        }
                    }
                    m_old = mn;
                }
                for (int64_t d = 0; d < HD; ++d)
                    err_new_r = std::max(err_new_r, std::fabs(nw[(size_t) ((i * NH + h) * HD + d)] - acc[d] / l));
            }
        }
    }
    // 2. new vs old everywhere
    double diff = 0, scale = 0;
    long long nonfinite_old = 0;   // decode-only: the decode output must be finite everywhere (a NaN would slip past every max() below)
    for (size_t i = 0; i < o.size(); ++i) {
        if (!dec_only) diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    if (dec_only || have_ref_old) for (float x : o) if (!std::isfinite(x)) ++nonfinite_old;
    // 3. speed
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0, ms_dec = 0;
    bool ok_im = true;
    if (dec_only) {
        // the decode kernel alone: 3 warm-up passes, then QA_DEC_REPS (default reps) timed passes of old_run (ceil(nq / 32)
        // batch calls each), hipEvent elapsed as below; ms_dec / dec_reps = one pass over all nq queries
        for (int w = 0; w < 3; ++w) old_run();
        ck(cudaDeviceSynchronize(), "warm-up");
        cudaEventRecord(e0);
        for (int r = 0; r < dec_reps; ++r) old_run();
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "time");
        cudaEventElapsedTime(&ms_dec, e0, e1);
    } else {
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    if (fmt == 1) {   // the INT8-MMA kernel: the same bounds as v2's, against FP64 and against v2
        double d_iv = 0;
        for (size_t i = 0; i < o.size(); ++i) d_iv = std::max(d_iv, (double) std::fabs(im[i] - nw[i]));
        float ms_im = 0, ms_v2 = 0;
        for (int round = 0; round < 2; ++round) {   // alternating, v2 then imma, twice; the second round counts
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) new_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_v2, e0, e1);
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) imma_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_im, e0, e1);
        }
        ok_im = err_im <= std::max(4.0 * err_old, 1e-6 * ref_scale) && d_iv <= 1e-4 * scale;
        std::printf("%s int8 IMMA ctx %lld, %lld queries: vs FP64 %.3g (v2 %.3g, FP32 %.3g); IMMA vs v2 %.3g (%.2g of scale); "
                    "v2 %.3f -> IMMA %.3f ms per chunk (%.2fx)\n", ok_im ? "PASS" : "FAIL", (long long) ctx, (long long) nq,
                    err_im, err_new, err_old, d_iv, d_iv / scale, ms_v2 / reps, ms_im / reps, ms_v2 / ms_im);
    }
    k::qsa_prompt_attn_set_imma(-1);
    }
    cudaFree(d_im);
    const bool ok1 = err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale) && ok_im;
    const bool ok2 = diff <= 1e-4 * scale;
    // fdot2 mode: the f16 rounding of q and the weights is by design, so the plain-FP64 and the new-vs-old checks are
    // reported, and the gate is the same-rounded reference (the kernel's f32 accumulation against FP64: ~1e-6 of scale)
    // the same-rounded model's own resolution: its residual against the live kernel measured 5.5e-5..1.1e-4 of the output
    // scale across shapes and both geometries (22.12.) - it is not a rounding point the model misses (q, P, the running
    // max, the unrounded l are mirrored), so it gates at 2e-4 and the cross-binary QA_REF gate (1e-4, a faithful rewrite
    // should give ~1e-6) is the one that decides a rewrite
    const bool ok_r = !fd || err_new_r <= 2e-4 * ref_scale;
    uint64_t sum = 1469598103934665603ull;   // the new kernel's output bits: two builds of it compare by this
    for (float f : nw) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        sum = (sum ^ b) * 1099511628211ull;
    }
    const bool ok_ref = !have_ref || diff_ref <= 1e-4 * ref_scale;   // cross-binary: a faithful rewrite keeps the kernel's arithmetic
    // cross-binary, the DECODE kernel's output `o`: folded into ok whenever QA_REF_OLD names a baseline (both modes)
    const bool ok_old = !have_ref_old || (diff_ref_old <= 1e-4 * ref_scale && nonfinite_old == 0);
    const char* fmt_s = fmt == 3 ? "nvfp4" : fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16";
    const std::string old_ref_s = have_ref_old ? "vs baseline old-binary " + std::to_string(diff_ref_old) + " (" + std::to_string(diff_ref_old / ref_scale) + " of scale); " : "";
    bool ok;
    if (dec_only) {
        // no new kernel ran, so the old-binary gate decides; without a baseline only the FP64 sanity bound (the FP32 decode
        // kernel measures 4e-7..1e-6 of the output scale, 22.12.; 1e-4 here) and the finite count - not a parity verdict
        ok = ok_old && nonfinite_old == 0 && err_old <= 1e-4 * ref_scale;
        uint64_t sum_old = 1469598103934665603ull;   // the decode output's bits, the same hash as the new output's
        for (float f : o) {
            uint32_t b;
            std::memcpy(&b, &f, 4);
            sum_old = (sum_old ^ b) * 1099511628211ull;
        }
        std::printf("%s %s decode-only ctx %lld, %lld queries: vs FP64 old %.3g (output scale %.3g); %sold output checksum %016llx\n",
                    ok ? "PASS" : "FAIL", fmt_s, (long long) ctx, (long long) nq, err_old, ref_scale, old_ref_s.c_str(), (unsigned long long) sum_old);
        std::printf("old kernel: %.3f ms per pass over %lld queries (batch 32) - %.1f us per batch of 32, 3 warm-up + %d timed passes\n",
                    ms_dec / dec_reps, (long long) nq, 1000.0 * ms_dec / dec_reps / (double) ((nq + batch - 1) / batch), dec_reps);
    } else {
    ok = (have_ref ? ok_ref : (fd ? ok_r : (ok1 && ok2))) && ok_old;
    std::printf("%s %s%s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); %s%s%s%.3f -> %.3f ms per chunk (%.2fx); new output checksum %016llx\n",
                ok ? "PASS" : "FAIL", fmt_s, fd ? " fdot2" : "", (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, fd ? (std::string("vs same-rounded ") + std::to_string(err_new_r) + " (" + std::to_string(err_new_r / ref_scale) + " of scale); ").c_str() : "",
                have_ref ? (std::string("vs baseline binary ") + std::to_string(diff_ref) + " (" + std::to_string(diff_ref / ref_scale) + " of scale); ").c_str() : "",
                old_ref_s.c_str(),
                ms_old / reps, ms_new / reps, ms_old / ms_new, (unsigned long long) sum);
    }
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    cudaFree((void*) pl.k_nvfp4); cudaFree((void*) pl.v_nvfp4);
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    int fails = 0;
#if defined(__HIP_PLATFORM_AMD__)
    {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return 2;
        const bool gfx11 = std::strncmp(prop.gcnArchName, "gfx11", 5) == 0, gfx12 = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
        if (!gfx11 && !gfx12) {
            // the wave32 FP32 kernel (qsa_prompt_attn_w32.cu): FP16 KV, the same checks against the decode kernel and FP64
            if (prop.warpSize != 32) {
                std::printf("SKIP: %s is not gfx11 / gfx12 (the matrix-core prompt attention), nor wave32 (the FP32 one)\n", prop.gcnArchName);
                return 77;
            }
            if (std::getenv("QA_FDOT2")) {   // the live FP16-dot kernels: nvfp4 pools (the serve's --kv nvfp4) and fp16 pools
                setenv("STRATA_W32_FDOT2", "1", 1);
                fails += run(3, ctx, nq, reps);
                fails += run(3, 1500, std::min<int64_t>(nq, 1500), reps);
                fails += run(3, 2100, std::min<int64_t>(nq, 256), reps);
                fails += run(3, 128, 128, reps);
                fails += run(0, ctx, nq, reps);
            } else {
                fails += run(0, ctx, nq, reps);
                fails += run(0, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
                fails += run(0, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
                fails += run(0, 128, 128, reps);                             // n = 1..128: waves without cells, a partial first step
                fails += run(3, ctx, nq, reps);                               // nvfp4 pools on the FP32 w32 kernel
                fails += run(3, 2100, std::min<int64_t>(nq, 256), reps);
            }
            std::printf("FAILURES: %d\n", fails);
            return fails;
        }
#if defined(_WIN32)
        _putenv_s("STRATA_HIP_WMMA", "1");
#else
        setenv("STRATA_HIP_WMMA", "1", 1);
#endif
    }
#endif
    fails += run(1, ctx, nq, reps);
#if !defined(__HIP_PLATFORM_AMD__)
    fails += run(0, ctx, nq, reps);   // FP16 KV: the RDNA4 kernel takes int8 KV only
    fails += run(2, ctx, nq, reps);   // Q4_0 KV (mode 4)
    fails += run(2, 1500, std::min<int64_t>(nq, 1500), reps);
#endif
    fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
    fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
