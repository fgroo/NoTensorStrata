// bench/qsa_decode_attn_bench.cpp - the decode attention's chunk + merge pass (qsa_decode_attn_batch) per KV format
// and selection width, timed on the real card (synthetic pools, no model); nvfp4's output against the fp16 pool's of
// the same inputs. The kernel the environment picks runs: STRATA_ATTN_PRE75, STRATA_ATTN_LANECELL,
// STRATA_ATTN_NVFP4_SPLITK ... (read once by the kernel library, so one process a configuration).
//
// usage: qsa_decode_attn_bench [n_q=1] [iters=200] [cap ...]      (default caps: 2051 4099 - top-k 2048 and 4096)

#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % n_bid);
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    const int n_q = argc > 1 ? std::atoi(argv[1]) : 1;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    std::vector<int64_t> caps;
    for (int i = 3; i < argc; ++i) caps.push_back(std::atoll(argv[i]));
    if (caps.empty()) caps = {2051, 4099};

    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 16384, n_blocks = N / 4, H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::printf("qsa_decode_attn_bench: n_head %lld x n_head_kv %lld, head_dim %lld, page %lld; %lld cells; n_q %d, %d iters\n",
                (long long) NH, (long long) H, (long long) D, (long long) s.page_size, (long long) N, n_q, iters);
    for (const char* v : {"STRATA_ATTN_PRE75", "STRATA_ATTN_LANECELL", "STRATA_ATTN_NVFP4_SPLITK", "STRATA_ATTN_MERGE_V2"})
        if (const char* e = std::getenv(v)) std::printf("  %s=%s\n", v, e);

    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> K((size_t) N * H * D), V((size_t) N * H * D);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);

    int32_t* ident = dalloc<int32_t>(n_blocks);
    { std::vector<int32_t> t((size_t) n_blocks); for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
      ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident"); }
    float *dK = dalloc<float>(K.size()), *dV = dalloc<float>(V.size());
    ck(cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice), "V");

    // the fp16 pool: the same inputs rounded to fp16 in the engine's own way (one append a cell)
    uint16_t* k16 = dalloc<uint16_t>((size_t) N * H * D);
    uint16_t* v16 = dalloc<uint16_t>((size_t) N * H * D);
    for (int64_t pos = 0; pos < N; ++pos)
        k::kv_append(k16, v16, ident, pos, dK + pos * H * D, dV + pos * H * D, s, nullptr);
    // the nvfp4 pool: one launch
    uint8_t* k4 = dalloc<uint8_t>((size_t) N * H * k::kv_nvfp4_bytes_per_head((int) D));
    uint8_t* v4 = dalloc<uint8_t>((size_t) N * H * k::kv_nvfp4_bytes_per_head((int) D));
    k::kv_append_nvfp4(k4, v4, ident, 0, N, dK, dV, s, nullptr, nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "fill");

    float* q = dalloc<float>((size_t) n_q * NH * D);
    { std::vector<float> hq((size_t) n_q * NH * D); for (auto& x : hq) x = nd(rng);
      ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q"); }

    for (const int64_t cap : caps) {
        const int64_t width = std::min<int64_t>(cap, N);
        std::vector<int32_t> hids((size_t) n_q * cap, 0), hst((size_t) n_q * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const std::vector<int32_t> sel = selection(N, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size\n"); return 2; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[(size_t) t * 4 + k::kStepPos] = (int32_t) (N - 1 - (n_q - 1 - t)); hst[(size_t) t * 4 + k::kStepNKv] = (int32_t) N;
            hst[(size_t) t * 4 + k::kStepNBid] = (int32_t) (N / 4); hst[(size_t) t * 4 + k::kStepWidth] = (int32_t) width;
        }
        int32_t* ids = dalloc<int32_t>((size_t) n_q * cap);
        int32_t* steps = dalloc<int32_t>((size_t) n_q * 4);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scratch = dalloc<float>((size_t) n_q * scr);
        float* out16 = dalloc<float>((size_t) n_q * NH * D);
        float* out4 = dalloc<float>((size_t) n_q * NH * D);
        k::QsaAttnPools p16, p4;
        p16.k_pool = k16; p16.v_pool = v16; p16.page_table = ident;
        p4.k_nvfp4 = k4; p4.v_nvfp4 = v4; p4.page_table = ident;

        cudaEvent_t t0, t1;
        ck(cudaEventCreate(&t0), "ev"); ck(cudaEventCreate(&t1), "ev");
        auto timeit = [&](const k::QsaAttnPools& p, float* out) -> float {
            for (int i = 0; i < 10; ++i) k::qsa_decode_attn_batch(q, p, ids, steps, cap, s, scratch, out, n_q, nullptr);
            ck(cudaDeviceSynchronize(), "warm");
            ck(cudaEventRecord(t0), "rec");
            for (int i = 0; i < iters; ++i) k::qsa_decode_attn_batch(q, p, ids, steps, cap, s, scratch, out, n_q, nullptr);
            ck(cudaEventRecord(t1), "rec");
            ck(cudaEventSynchronize(t1), "sync");
            float ms = 0.f;
            ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
            return ms * 1000.f / iters;
        };
        const float us16 = timeit(p16, out16);
        const float us4 = timeit(p4, out4);
        std::vector<float> a((size_t) n_q * NH * D), b((size_t) n_q * NH * D);
        ck(cudaMemcpy(a.data(), out16, a.size() * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b.data(), out4, b.size() * 4, cudaMemcpyDeviceToHost), "b");
        double max_abs = 0, cos_min = 1;
        for (int t = 0; t < n_q; ++t)
            for (int64_t h = 0; h < NH; ++h) {
                double dot = 0, na = 0, nb = 0;
                for (int64_t d = 0; d < D; ++d) {
                    const double x = a[((size_t) t * NH + h) * D + d], y = b[((size_t) t * NH + h) * D + d];
                    max_abs = std::max(max_abs, std::fabs(x - y)); dot += x * y; na += x * x; nb += y * y;
                }
                cos_min = std::min(cos_min, dot / std::sqrt(na * nb + 1e-30));
            }
        std::printf("  cap %5lld: fp16 %7.1f us   nvfp4 %7.1f us   (n_q %d; x10 QSA layers a token: %.2f / %.2f ms)   "
                    "nvfp4 vs fp16: max |diff| %.3e, min cosine %.6f\n", (long long) cap, us16, us4, n_q, us16 * 10 / 1000,
                    us4 * 10 / 1000, max_abs, cos_min);
        (void) cudaFree(ids); (void) cudaFree(steps); (void) cudaFree(scratch); (void) cudaFree(out16); (void) cudaFree(out4);
        (void) cudaEventDestroy(t0); (void) cudaEventDestroy(t1);
    }
    return 0;
}
