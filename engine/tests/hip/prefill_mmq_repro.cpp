// Standalone repro: the fused gate/up blob (one [2*n_ff, n_embd] IQ2_XXS matrix per expert), the
// scatter quantizer and the grouped MMQ product - against the CPU truth. Mirrors forward_moe_chunk's
// exact call shapes; fails fast at the first divergence.
// argv[6]=1: the walk's DOWN shape ([E, NFF] per expert, Q8_0-down class) - weights [2304, 1152],
// activations [routes, 1152], the K tail 1152 = 4.5 x 256, the pad512(1152) = 1536 xq stride.
#include "strata/prefill/moe_mmq.hpp"
#include "ggml.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void hck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { hck(hipMalloc(&p, n), "malloc"); }
    ~Dev() { if (p) hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

}  // namespace

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 16;      // tokens
    const int gather_mode = argc > 2 ? std::atoi(argv[2]) : 0;   // 0 scatter, 1 gather by src, 2 plain rows (the walk's h)
    const bool fallback = argc > 3 ? std::atoi(argv[3]) != 0 : false;
    const int E = 2304, NFF = 1152, K = 8, NEXP = argc > 7 ? std::atoi(argv[7]) : 16;      // Inkling-2-Mini widths, few experts for the CPU truth
    if (NEXP < 1) { std::fprintf(stderr, "n_expert must be >= 1\n"); return 3; }
    const ggml_type gu_type = argc > 4 ? (ggml_type) std::atoi(argv[4]) : GGML_TYPE_Q2_0;
    // argv[6] nonzero: the DOWN shape ([E, NFF] per expert - the walk's down product; the K tail
    // 1152 = 4.5 x 256 and the pad512(1152) = 1536 xq stride are the layout specifics under test)
    const bool down_shape = argc > 6 && std::atoi(argv[6]) != 0;
    // argv[8]: the expert SLOT stride in bytes (0 = tight); nonzero mirrors the walk's staged
    // slots (blob_bytes padded to a whole lcm(gu,d) block: the product strides whole type blocks)
    const size_t slot_bytes = argc > 8 ? (size_t) std::strtoull(argv[8], nullptr, 10) : 0;
    // argv[9]: max_rows override (0 = the true per-expert max); the walk's card-tables path passes
    // the worst case (routes) and the launch grid is sized from it
    const int max_rows_arg = argc > 9 ? std::atoi(argv[9]) : 0;
    // argv[10]: a bounds file (129 int32: the walk's real route table); argv[11]: a raw q8 buffer
    // (the walk's hq bytes replayed verbatim - rows*pad512(kc)*136/128 bytes)
    const char* bounds_file = argc > 10 && std::strcmp(argv[10], "0") != 0 ? argv[10] : nullptr;
    const char* xq_file = argc > 11 && std::strcmp(argv[11], "0") != 0 ? argv[11] : nullptr;
    // argv[12]: the plane's offset inside each slot (the walk's down sits at down_off, after the gu)
    const size_t plane_off = argc > 12 ? (size_t) std::strtoull(argv[12], nullptr, 10) : 0;
    // argv[13]: a raw wq image (NEXP*stride bytes) uploaded verbatim - the real distinct planes
    const char* wq_file = argc > 13 && std::strcmp(argv[13], "0") != 0 ? argv[13] : nullptr;
    // argv[14]: nonzero - park a dummy allocation of N GiB first so the buffers land at high
    // VRAM addresses (the walk's expert arena sits at ~12 GiB; address-dependent kernel bugs)
    {
        void* dummy = nullptr;
        if (argc > 14 && std::atoi(argv[14]) > 0) {
            const size_t gib = (size_t) std::atoi(argv[14]) << 30;
            if (hipMalloc(&dummy, gib) != hipSuccess) { std::fprintf(stderr, "dummy alloc of %zu B failed\n", gib); return 3; }
            std::fprintf(stderr, "dummy at %p (%zu MiB)\n", dummy, gib >> 20);
        }
    }
    const int64_t wr = down_shape ? E : 2 * NFF;   // the Product's rows
    const int64_t kc = down_shape ? NFF : E;       // the Product's columns (the activation K)
    // IQ1_S (and other i-quants) need an importance matrix on the host path: all ones is valid
    std::vector<float> imat;
    if (ggml_blck_size(gu_type) >= 256) {
        const int64_t nb = wr * (kc / ggml_blck_size(gu_type));
        imat.assign((size_t) nb, 1.f);
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-2.f, 2.f);

    const size_t raw_blob = strata::prefill::mmq::matrix_bytes((int) gu_type, wr, kc);
    const size_t stride = slot_bytes ? slot_bytes : raw_blob + plane_off;   // the expert stride the product sees
    const size_t blob_bytes = stride;   // truth-loop addressing
    std::vector<uint8_t> wq((size_t) NEXP * stride);   // zero-init: slot pads stay zero
    if (wq_file) {
        FILE* fw = std::fopen(wq_file, "rb");
        if (!fw) { std::fprintf(stderr, "wq open failed\n"); return 3; }
        if (std::fread(wq.data(), 1, wq.size(), fw) != wq.size()) { std::fprintf(stderr, "wq short read (%zu)\n", wq.size()); return 3; }
        std::fclose(fw);
        std::fprintf(stderr, "wq image: %zu bytes (%d experts x %zu)\n", wq.size(), NEXP, stride);
    } else {
    std::vector<std::vector<float>> wfp(NEXP, std::vector<float>((size_t) wr * kc));
    for (auto& w : wfp) for (float& v : w) v = u(rng);
    {
        for (int e = 0; e < NEXP; ++e)
            ggml_quantize_chunk(gu_type, wfp[(size_t) e].data(),
                                wq.data() + (size_t) e * stride + plane_off, 0, wr, kc, imat.empty() ? nullptr : imat.data());
    }
    // argv[5]: a raw blob to fill EVERY expert's plane with (real weights; rows*w_cols bytes must
    // cover it); "0" = none.  The truth loop reads the real bytes back through to_float.
    std::vector<uint8_t> real;
    if (argc > 5 && std::strcmp(argv[5], "0") != 0) {
        FILE* f = std::fopen(argv[5], "rb");
        if (!f) { std::fprintf(stderr, "blob open failed\n"); return 3; }
        real.resize((size_t) wr * ggml_row_size(gu_type, kc));
        size_t got = std::fread(real.data(), 1, real.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "real blob: %zu of %zu bytes\n", got, real.size());
        for (int e = 0; e < NEXP; ++e)
            std::copy(real.begin(), real.end(), wq.begin() + (size_t) e * stride + plane_off);
    }
    }

    // gather_mode 2: the rows are already in grouped order (the walk's h): routes rows of kc
    const int routes = T * K;
    std::vector<float> x((size_t) (gather_mode == 2 ? routes : T) * kc);
    for (float& v : x) v = u(rng);

    std::vector<int32_t> ids(routes), slot(routes), src(routes), row_exp(routes), bounds(NEXP + 1, 0), cnt(NEXP, 0);
    if (bounds_file) {   // the walk's real route table: bounds verbatim, rows in expert order
        FILE* fb = std::fopen(bounds_file, "rb");
        if (!fb) { std::fprintf(stderr, "bounds open failed\n"); return 3; }
        bounds.resize(NEXP + 1);
        if (std::fread(bounds.data(), 4, NEXP + 1, fb) != (size_t) NEXP + 1) { std::fprintf(stderr, "bounds short read\n"); return 3; }
        std::fclose(fb);
        for (int e = 0; e < NEXP; ++e) cnt[(size_t) e] = bounds[(size_t) e + 1] - bounds[(size_t) e];
        for (int r = 0; r < routes; ++r) {   // row_exp[r] = the expert owning grouped row r
            int e = 0;
            while (e + 1 < NEXP && r >= bounds[(size_t) e + 1]) ++e;
            row_exp[(size_t) r] = e;
            src[(size_t) r] = r;   // gather_mode 2: the row is its own truth row
        }
    } else {
    std::poisson_distribution<int> pd(24);
    for (int i = 0; i < routes; ++i) { ids[(size_t) i] = std::min(pd(rng), NEXP - 1); ++cnt[(size_t) ids[(size_t) i]]; }
    {
        std::vector<int32_t> fill(NEXP, 0);
        int cur = 0;
        for (int e = 0; e < NEXP; ++e) { bounds[(size_t) e] = cur; fill[(size_t) e] = cur; cur += cnt[(size_t) e]; }
        bounds[(size_t) NEXP] = cur;
        for (int i = 0; i < routes; ++i) {
            const int32_t e = ids[(size_t) i], p = fill[(size_t) e]++;
            slot[(size_t) i] = p;
            src[(size_t) p] = i / K;
            row_exp[(size_t) p] = e;
        }
    }
    }
    int mr = 0;
    for (int e = 0; e < NEXP; ++e) mr = std::max(mr, cnt[(size_t) e]);

        std::vector<int32_t> ident(routes);
    for (int i = 0; i < routes; ++i) ident[(size_t) i] = i;
    Dev dw(wq.size()), dx(x.size() * 4), dslot(slot.size() * 4), dsrc(src.size() * 4), did(ident.size() * 4),
        drow(row_exp.size() * 4), dbounds(bounds.size() * 4);
    hck(hipMemcpy(dw.p, wq.data(), wq.size(), hipMemcpyHostToDevice), "w up");
    hck(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "x up");
    hck(hipMemcpy(dslot.p, slot.data(), slot.size() * 4, hipMemcpyHostToDevice), "slot up");
        hck(hipMemcpy(dsrc.p, src.data(), src.size() * 4, hipMemcpyHostToDevice), "src up");
    hck(hipMemcpy(did.p, ident.data(), ident.size() * 4, hipMemcpyHostToDevice), "ident up");
    hck(hipMemcpy(drow.p, row_exp.data(), row_exp.size() * 4, hipMemcpyHostToDevice), "row_exp up");
    hck(hipMemcpy(dbounds.p, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice), "bounds up");
    hipStream_t st = nullptr;
    strata::prefill::mmq::Context ctx;

    const size_t q8b = strata::prefill::mmq::q8_bytes(routes, kc);
    // down_shape mirrors the walk's hq geometry: the padded over-read tail zeroed once, then the
    // 0xAB guard bytes the kernel may READ past the tail (rows past total_rows)
    const size_t zero_tail = down_shape ? (slot_bytes ? 165632 : 4096) : 4096;
    Dev dxq(q8b + zero_tail + 1024);
    hck(hipMemsetAsync(dxq.p, 0, q8b + zero_tail, st), "xq zero");
    {
        std::vector<uint8_t> guard(1024, 0xAB);
        hck(hipMemcpyAsync((uint8_t*) dxq.p + q8b + zero_tail, guard.data(), 1024, hipMemcpyHostToDevice, st), "guard up");
    }
    if (xq_file) {   // replay the walk's hq bytes verbatim (quantize skipped; truth loop off)
        FILE* fx = std::fopen(xq_file, "rb");
        if (!fx) { std::fprintf(stderr, "xq open failed\n"); return 3; }
        std::vector<uint8_t> hq(q8b);
        if (std::fread(hq.data(), 1, q8b, fx) != q8b) { std::fprintf(stderr, "xq short read (%zu)\n", q8b); return 3; }
        std::fclose(fx);
        hck(hipMemcpy(dxq.p, hq.data(), q8b, hipMemcpyHostToDevice), "xq replay");
    } else if (gather_mode == 2)
        strata::prefill::mmq::quantize((const float*) dx.p, nullptr, dxq.p, (int) gu_type, kc, kc, routes, st);
    else if (gather_mode == 1)
        strata::prefill::mmq::quantize((const float*) dx.p, (const int32_t*) dsrc.p, dxq.p, (int) gu_type, kc, kc, routes, st);
    else
        strata::prefill::mmq::quantize_scatter((const float*) dx.p, (const int32_t*) dslot.p, (const int32_t*) dsrc.p,
                                               dxq.p, (int) gu_type, kc, kc, T, K, st);
    hck(hipStreamSynchronize(st), "quantize sync");

    const size_t gu_b = (size_t) routes * wr * 4;
    Dev dgu(gu_b);
    {   // the walk's dst plane holds the gu product's output when the down runs: pre-fill with a
        // large finite marker so unwritten elements are detectable in the scan
        std::vector<float> pre(gu_b / 4, 1e30f);
        hck(hipMemcpyAsync(dgu.p, pre.data(), gu_b, hipMemcpyHostToDevice, st), "gu prefill");
    }
    strata::prefill::mmq::Product p;
    p.w = (const uint8_t*) dw.p + plane_off; p.type = (int) gu_type;
    p.w_rows = wr; p.w_cols = kc; p.expert_bytes = blob_bytes;
    p.n = NEXP; p.xq = dxq.p; p.bounds = (const int32_t*) dbounds.p; p.ids = (const int32_t*) did.p;   // dst row = ids[x row]: identity = expert order
    p.total_rows = routes; p.max_rows = max_rows_arg > 0 ? max_rows_arg : mr;
    p.dst = (float*) dgu.p; p.ld_dst = wr;
    p.force_fallback = fallback;
    ctx.run(p, st);
    hck(hipStreamSynchronize(st), "product sync");

    std::vector<float> got((size_t) routes * wr, 0.f);
    hck(hipMemcpy(got.data(), dgu.p, got.size() * 4, hipMemcpyDeviceToHost), "gu down");

    // argv[15]: the walk's OTHER form A/B (the per-expert n=1 launches, forward_moe_chunk's
    // fallback branch) into a second plane, then the bitwise diff vs the grouped product: the
    // value-class question (bit-identical / the accumulation-reorder tie-flip class / worse)
    if (argc > 15 && std::atoi(argv[15]) != 0) {
        Dev dab(gu_b);
        hck(hipMemsetAsync(dab.p, 0xAB, gu_b, st), "ab fill");
        for (int e = 0; e < NEXP; ++e) {
            const int32_t lo = bounds[(size_t) e], hi = bounds[(size_t) e + 1];
            if (hi <= lo) continue;
            strata::prefill::mmq::Product p1;
            p1.w = (const uint8_t*) dw.p + plane_off + (size_t) e * blob_bytes; p1.type = (int) gu_type;
            p1.w_rows = wr; p1.w_cols = kc; p1.expert_bytes = 0;
            p1.n = 1; p1.xq = dxq.p; p1.bounds = (const int32_t*) dbounds.p + e; p1.ids = (const int32_t*) did.p;
            p1.total_rows = routes; p1.max_rows = std::max<int32_t>(1, hi - lo);
            p1.dst = (float*) dab.p; p1.ld_dst = wr;
            p1.force_fallback = fallback;
            ctx.run(p1, st);
        }
        hck(hipStreamSynchronize(st), "ab sync");
        std::vector<float> got2((size_t) routes * wr);
        hck(hipMemcpy(got2.data(), dab.p, got2.size() * 4, hipMemcpyDeviceToHost), "ab down");
        long long bit_diff = 0;
        double ab_mx = 0, ab_rel = 0, ab_den = 0;
        int ab_first = -1;
        for (size_t i = 0; i < got.size(); ++i) {
            const float a = got[i], b = got2[i];
            if (std::memcmp(&a, &b, 4) != 0) {
                ++bit_diff;
                if (ab_first < 0) ab_first = (int) i;
            }
            const double d = (double) a - b;
            ab_mx = std::max(ab_mx, std::fabs(d));
            ab_den += (double) b * b;
        }
        ab_rel = ab_den > 0 ? std::sqrt(ab_mx * ab_mx / ab_den) : 0.0;
        std::printf("  A/B grouped n=%d vs per-expert n=1: bit-diff %lld/%zu (%.4g%%), max|d| %.3e, rel %.3e, first cell %d\n",
                    NEXP, bit_diff, got.size(), 100.0 * bit_diff / (double) got.size(), ab_mx, ab_rel, ab_first);
    }

    const auto* tr = ggml_get_type_traits(gu_type);
    const size_t rb = ggml_row_size(gu_type, kc);
    double err2 = 0, ref2 = 0, mx = 0;
    int nans = 0;
    std::vector<float> wd((size_t) wr * kc), xd(kc);
    // the full-output NaN/unwritten scan (every route, every row) - the walk's poison is one element
    long long scan_nan = 0, scan_garbage = 0;
    int scan_first_r = -1, scan_first_c = -1;
    for (int i = 0; i < routes; ++i) {
        for (int64_t r = 0; r < wr; ++r) {
            const float g = got[(size_t) i * wr + r];
            if (std::isnan(g)) {
                ++scan_nan;
                if (scan_first_r < 0) { scan_first_r = i; scan_first_c = (int) r; }
            } else if (std::fabs(g) > 1e20f) {   // the 1e30 pre-fill marks unwritten elements
                ++scan_garbage;
                if (scan_first_r < 0) { scan_first_r = i; scan_first_c = (int) r; }
            }
        }
    }
    {   // the per-expert NaN counts and the NaN columns of the first NaN expert
        std::string per;
        int nan_cols_lo = -1, nan_cols_hi = -1, nan_e = -1;
        for (int e = 0; e < NEXP; ++e) {
            long long enan = 0;
            for (int r = bounds[(size_t) e]; r < bounds[(size_t) e + 1]; ++r)
                for (int64_t c = 0; c < wr; ++c)
                    enan += std::isnan(got[(size_t) r * wr + c]);
            if (enan > 0) {
                per += " e" + std::to_string(e) + ":" + std::to_string(enan);
                if (nan_e < 0) {
                    nan_e = e;
                    for (int64_t c = 0; c < wr; ++c)
                        if (std::isnan(got[(size_t) bounds[(size_t) e] * wr + c])) {
                            if (nan_cols_lo < 0) nan_cols_lo = (int) c;
                            nan_cols_hi = (int) c;
                        }
                }
            }
        }
        if (!per.empty()) std::printf("  nan experts:%s | e%d first-row NaN cols %d..%d\n", per.c_str(), nan_e, nan_cols_lo, nan_cols_hi);
    }
    for (int i = 0; i < routes && i < 8 && !xq_file; ++i) {
        const int e = row_exp[(size_t) i], tok = gather_mode == 2 ? i : src[(size_t) i];
        for (int64_t r = 0; r < wr; ++r)
            tr->to_float(wq.data() + (size_t) e * blob_bytes + plane_off + (size_t) r * rb, wd.data() + (size_t) r * kc, kc);
        const float* xr = x.data() + (size_t) (gather_mode == 2 ? (size_t) i * kc : (size_t) tok * kc);
        std::copy_n(xr, (size_t) kc, xd.begin());
        for (int64_t r = 0; r < wr; ++r) {
            double acc = 0;
            for (int64_t c = 0; c < kc; ++c) acc += (double) wd[(size_t) r * kc + c] * xd[(size_t) c];
            const float g = got[(size_t) i * wr + r];
            const double d = (double) g - acc;
            err2 += d * d; ref2 += acc * acc;
            mx = std::max(mx, std::fabs(d));
            if (std::isnan(g)) ++nans;
        }
    }
    const double rel = ref2 > 0 ? std::sqrt(err2 / ref2) : 0.0;
    std::printf("%s type=%d down_shape=%d gather=%d fallback=%d T=%d n_exp=%d slot=%zu [%lld, %lld]: rel_l2=%.3e max=%.3f nan=%d"
                " | scan: nan %lld unwritten %lld first (%d, %d)\n",
                (rel > 0.05 || nans > 0 || scan_nan > 0) ? "FAIL" : "pass",
                (int) gu_type, (int) down_shape, gather_mode, (int) fallback, T, NEXP, slot_bytes,
                (long long) wr, (long long) kc, rel, mx, nans, scan_nan, scan_garbage, scan_first_r, scan_first_c);
    return 0;
}
