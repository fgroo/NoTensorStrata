// ncx_requant_probe.cpp - Feasibility-gate quantification (HOST ONLY, no GPU):
// what would ONE requant step GGUF IQ3_XXS -> native ncx codecs (S3_K / MXFP4 / E8P) cost in
// weight-space error, on the real routed experts of the GSQ-RCO IQ3_XXS GGUF?
//
//   dequant: gguf_iq::dequant_row_host (bit-exact vs engine/src/quant/dequant.cpp)
//   encode:  MSE-chosen superblock/group scales, payload matched bit-layout-wise to ncx_codec.cuh
//            decoders (DC_S3 / DC_MX / DC_E8P), then decoded back with the SAME formulas the
//            RDNA2 tuned kernels use, and compared against the GGUF dequantized weights.
//
// Relative L2 in the FWHT128-rotated basis equals the unrotated one (128-orthogonal transform),
// both are measured. build: see scratch build line in the dev log.
#include "nemochonk_pack.hpp"

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#define NCX_GGUF_IQ_HOST_ONLY
#include "nemochonk_gguf_iq.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace nemochonk;

static inline float half_bits_f32(uint16_t h) { return gguf_iq::fp16_bits_to_f32(h); }
static uint16_t f32_to_f16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half += 1u;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000u) half += 1u;
    return (uint16_t)half;
}

// ---- FWHT128 (unnormalized +-1), same transform family as fwht128_smem ----
static void fwht128(float* a) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const float x = a[j], y = a[j + len];
                a[j] = x + y;
                a[j + len] = x - y;
            }
}

// ---------------- encoders matched to ncx_codec.cuh decoders ----------------
// S3_K (DC_S3, 102 B/sb): d f16 | u[4] u8 | 64B lo (2b/weight seq) | 32B hi (1b/weight seq)
//   w = d*u[g]/255 * (q - 3.5), q in 0..7. MSE clip search over per-sb scale factor.
static void encode_s3k(const float* w, uint8_t* sb_out) {  // 256 floats -> 102 bytes
    float gmax[4] = {}, amax = 0.f;
    for (int i = 0; i < 256; ++i) {
        const float a = std::fabs(w[i]);
        gmax[i >> 6] = std::max(gmax[i >> 6], a);
        amax = std::max(amax, a);
    }
    if (amax == 0.f) { std::memset(sb_out, 0, 102); return; }
    // clip candidates: max coverage is exact; smaller scales trade clipping vs step (MSE-optimal)
    static const float clips[] = {1.0f, 0.97f, 0.94f, 0.90f, 0.85f, 0.80f, 0.75f};
    float best_mse = 1e30f;
    uint8_t best[102];
    for (float cf : clips) {
        const uint16_t dh = f32_to_f16_rn(amax * cf / 3.5f);
        const float d = half_bits_f32(dh);
        if (d <= 0.f) continue;
        uint8_t sb[102];
        std::memcpy(sb, &dh, 2);
        float eff[4];
        bool ok = true;
        for (int g = 0; g < 4; ++g) {
            int ug = (int)std::lrint(255.0 * (double)gmax[g] / (3.5 * (double)d));
            ug = std::clamp(ug, 0, 255);
            if (gmax[g] > 0.f && ug == 0) ug = 1;
            sb[2 + g] = (uint8_t)ug;
            eff[g] = d * (float)ug * (1.0f / 255.0f);
        }
        float mse = 0.f;
        uint8_t lo[64] = {}, hi[32] = {};
        for (int t = 0; t < 256; ++t) {
            const float e = eff[t >> 6];
            int q = e > 0.f ? (int)std::lrint(w[t] / e + 3.5f) : 3;  // e==0 only if whole sb zero
            q = std::clamp(q, 0, 7);
            const float r = w[t] - e * (float)(q - 3.5);
            mse += r * r;
            lo[t >> 2] |= (uint8_t)((q & 3) << (2 * (t & 3)));
            hi[t >> 3] |= (uint8_t)(((q >> 2) & 1) << (t & 7));
        }
        if (!ok) continue;
        std::memcpy(sb + 6, lo, 64);
        std::memcpy(sb + 70, hi, 32);
        if (mse < best_mse) {
            best_mse = mse;
            std::memcpy(best, sb, 102);
        }
    }
    std::memcpy(sb_out, best, 102);
}
static void decode_s3k(const uint8_t* sb, float* y) {
    const float d = half_bits_f32((uint16_t)(sb[0] | (sb[1] << 8)));
    float eff[4];
    for (int g = 0; g < 4; ++g) eff[g] = d * (float)sb[2 + g] * (1.0f / 255.0f);
    for (int t = 0; t < 256; ++t) {
        const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
        y[t] = eff[t >> 6] * ((float)q - 3.5f);
    }
}

// MXFP4 (DC_MX): nibbles low-first per byte, one u8 UE8M0 scale per 32 weights
static const float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
static uint8_t e2m1_encode(float v, float scale) {
    if (v == 0.f || scale <= 0.f) return 0;
    const float x = std::fabs(v) / scale;
    int best = 0;
    float bd = 1e30f;
    for (int i = 1; i < 8; ++i) {
        const float dd = std::fabs(x - kE2M1[i]);
        if (dd < bd) { bd = dd; best = i; }
    }
    return (uint8_t)(best | (v < 0.f ? 8 : 0));
}
static void encode_mxfp4(const float* w, uint8_t* nib, uint8_t* sc) {  // 256 w -> 128 + 8
    for (int b32 = 0; b32 < 8; ++b32) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(w[b32 * 32 + i]));
        int e;
        float scale;
        if (amax == 0.f) { e = 255; scale = 0.f; }
        else {
            const int le = (int)std::ceil(std::log2(amax / 6.0));
            e = std::clamp(127 + le, 1, 254);
            scale = std::ldexp(1.0f, e - 127);
        }
        sc[b32] = (uint8_t)e;
        for (int i = 0; i < 16; ++i) {
            const uint8_t lo = e2m1_encode(w[b32 * 32 + 2 * i], scale);
            const uint8_t hi = e2m1_encode(w[b32 * 32 + 2 * i + 1], scale);
            nib[b32 * 16 + i] = (uint8_t)(lo | (hi << 4));
        }
    }
}
static void decode_mxfp4(const uint8_t* nib, const uint8_t* sc, float* y) {
    for (int t = 0; t < 256; ++t) {
        const uint8_t byte = nib[t >> 1];
        const int v = (t & 1) ? (byte >> 4) : (byte & 15);
        const int e = sc[t >> 5];
        y[t] = (e == 255) ? 0.f : kE2M1[v & 7] * std::ldexp(1.0f, e - 127) * ((v & 8) ? -1.f : 1.f);
    }
}

// E8P (DC_E8P, 70 B/sb): d f16 | u[4] u8 | 32x u16 (idx byte + sign byte) ; mags from pack table
static float g_e8p_tab[256 * 8];  // loaded from the Ultra pack's sq.e8p_tables
static void encode_e8p(const float* w, uint8_t* sb_out) {  // 256 -> 70
    float gmax[4] = {}, amax = 0.f;
    for (int i = 0; i < 256; ++i) {
        const float a = std::fabs(w[i]);
        gmax[i >> 6] = std::max(gmax[i >> 6], a);
        amax = std::max(amax, a);
    }
    if (amax == 0.f) { std::memset(sb_out, 0, 70); return; }
    // table magnitudes are small integers (Ultra table max = 4): eff must sit near gmax/M,
    // so the fp16 d carries amax/(M*255) and u[g] the per-64 fraction of amax.
    float M = 1.f;
    for (size_t i = 0; i < 256 * 8; ++i) M = std::max(M, g_e8p_tab[i]);
    const uint16_t dh = f32_to_f16_rn(amax / M);
    const float d = half_bits_f32(dh);
    std::memcpy(sb_out, &dh, 2);
    float eff[4];
    for (int g = 0; g < 4; ++g) {
        int ug = (int)std::lrint(255.0 * (double)gmax[g] / (double)amax);
        ug = std::clamp(ug, gmax[g] > 0.f ? 1 : 0, 255);
        sb_out[2 + g] = (uint8_t)ug;
        eff[g] = d * (float)ug * (1.0f / 255.0f);
    }
    for (int l8 = 0; l8 < 32; ++l8) {  // 32 groups of 8 weights
        const float* x = w + l8 * 8;
        const float e = eff[l8 >> 3];
        float bm = 1e30f;
        int bidx = 0;
        uint8_t bsg = 0;
        for (int idx = 0; idx < 256; ++idx) {
            float mse = 0.f;
            uint8_t sg = 0;
            for (int k = 0; k < 8; ++k) {
                const float m = g_e8p_tab[idx * 8 + k];
                const float r = std::fabs(x[k]) - e * m;
                mse += r * r;
                if (x[k] < 0.f) sg |= (uint8_t)(1u << k);
            }
            if (mse < bm) { bm = mse; bidx = idx; bsg = sg; }
        }
        const uint16_t v = (uint16_t)(bidx | ((uint16_t)bsg << 8));
        std::memcpy(sb_out + 6 + 2 * l8, &v, 2);
    }
}
static void decode_e8p(const uint8_t* sb, float* y) {
    const float d = half_bits_f32((uint16_t)(sb[0] | (sb[1] << 8)));
    float eff[4];
    for (int g = 0; g < 4; ++g) eff[g] = d * (float)sb[2 + g] * (1.0f / 255.0f);
    for (int l8 = 0; l8 < 32; ++l8) {
        uint16_t v;
        std::memcpy(&v, sb + 6 + 2 * l8, 2);
        const float e = eff[l8 >> 3];
        for (int k = 0; k < 8; ++k) {
            const float mag = g_e8p_tab[(v & 255) * 8 + k];
            y[l8 * 8 + k] = ((v >> (8 + k)) & 1) ? -e * mag : e * mag;
        }
    }
}

// ---------------- metrics ----------------
struct Stat {
    double sum_rel2 = 0;      // sum of (err²)/‖w‖²  (relative squared)
    double min_snr = 1e30, max_snr = -1e30;
    std::vector<double> snrs;  // per tensor, dB
    long n = 0;
    void add(const float* w, const float* what, size_t n_el) {
        double e2 = 0, w2 = 0;
        for (size_t i = 0; i < n_el; ++i) {
            const double r = (double)what[i] - (double)w[i];
            e2 += r * r;
            w2 += (double)w[i] * (double)w[i];
        }
        const double rel2 = e2 / (w2 > 0 ? w2 : 1);
        sum_rel2 += rel2;
        const double snr = -10.0 * std::log10(rel2 > 0 ? rel2 : 1e-30);
        snrs.push_back(snr);
        min_snr = std::min(min_snr, snr);
        max_snr = std::max(max_snr, snr);
        ++n;
    }
    double pooled_snr_db() const { return -10.0 * std::log10(sum_rel2 / (double)std::max(1L, n)); }
    double pct(double p) {
        if (snrs.empty()) return 0;
        std::vector<double> s = snrs;
        std::sort(s.begin(), s.end());
        return s[(size_t)std::clamp((size_t)(p * (double)(s.size() - 1) + 0.5), (size_t)0, s.size() - 1)];
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.gguf Ultra.strata [layer_a] [layer_b]\n", argv[0]);
        return 2;
    }
    Pack gg, ul;
    std::string err;
    if (!gg.open(argv[1], err)) { std::fprintf(stderr, "gguf: %s\n", err.c_str()); return 1; }
    if (!gg.is_gguf) { std::fprintf(stderr, "not a gguf\n"); return 1; }
    if (!ul.open(argv[2], err)) { std::fprintf(stderr, "strata: %s\n", err.c_str()); return 1; }
    if (const Tensor* e8 = ul.find("sq.e8p_tables")) {
        if (e8->bytes == 2048) {
            std::vector<uint8_t> raw(2048);
            ul.pread_all(raw.data(), e8->off, 2048);
            for (size_t i = 0; i < 2048; ++i) g_e8p_tab[i] = (float)raw[i];
            std::fprintf(stderr, "[probe] e8p table loaded from Ultra pack (2048 B)\n");
        } else {
            std::fprintf(stderr, "[probe] e8p table unexpected size %llu\n", (unsigned long long)e8->bytes);
        }
    }
    constexpr int64_t IDIM = 4096, LAT = 768;
    std::fprintf(stderr, "[probe] gguf experts=%zu\n", gg.experts.size());
    std::fprintf(stderr, "[probe] per-MoE-layer expert codec pair (c1=w1, c2=w2):\n");
    std::vector<int> auto_layers;
    {
        bool seen_c1[34] = {}, need_c2_26 = true;
        for (size_t m = 0; m < gg.moe_ids.size(); ++m) {
            const Expert& x = gg.experts[m * (size_t)gg.n_experts];
            std::fprintf(stderr, "  blk.%-3d c1=%u(%s) c2=%u(%s)\n", gg.moe_ids[m], x.c1, gguf_iq::code_name(x.c1), x.c2,
                         gguf_iq::code_name(x.c2));
            if (!seen_c1[x.c1]) { seen_c1[x.c1] = true; auto_layers.push_back(gg.moe_ids[m]); }
            if (x.c2 == 26) need_c2_26 = false;
        }
        if (need_c2_26)
            for (size_t m = 0; m < gg.moe_ids.size(); ++m)
                if (gg.experts[m * (size_t)gg.n_experts].c2 == 26) { auto_layers.push_back(gg.moe_ids[m]); break; }
    }
    std::vector<int> LAYERS;
    for (int i = 3; i < argc; ++i) LAYERS.push_back(std::atoi(argv[i]));
    if (LAYERS.empty()) LAYERS = auto_layers;
    std::fprintf(stderr, "[probe] sampling layers:");
    for (int L : LAYERS) std::fprintf(stderr, " %d", L);
    std::fprintf(stderr, "\n");
    uint64_t tot = 0;
    for (auto& x : gg.experts) tot += x.bytes;
    std::fprintf(stderr, "[probe] expert bytes total %.2f GiB (as-stored IQ3_XXS)\n", tot / 1073741824.0);

    // stats keyed by the tensor's own GGUF source code (which: 0=w1 1=w2)
    Stat s3[2][34], mx[2][34], e8[2][34];
    std::atomic<size_t> next{0};
    std::mutex mu;
    const int nexp = gg.n_experts;
    auto worker = [&]() {
        std::vector<uint8_t> slab(3342336 + 4096);
        std::vector<float> w(4096 * 768), w2(4096 * 768), wr(4096 * 768), wd(4096 * 768);
        std::vector<uint8_t> enc(4096 * 768 / 256 * 262 + 256);
        while (true) {
            const size_t li = next.fetch_add(1);
            const size_t li_total = LAYERS.size() * (size_t)nexp;
            if (li >= li_total) break;
            const int L = LAYERS[li / (size_t)nexp];
            const int e = (int)(li % (size_t)nexp);
            // find expert index: moe order == order in gg.experts (moe_ids[i]*512+e)
            int gi = -1;
            for (size_t m = 0; m < gg.moe_ids.size(); ++m)
                if (gg.moe_ids[m] == L) { gi = (int)(m * (size_t)nexp + e); break; }
            if (gi < 0) continue;
            const Expert& x = gg.experts[gi];
            if (!gg.read_expert(slab.data(), x)) { std::lock_guard<std::mutex> lk(mu); std::fprintf(stderr, "read_expert failed L%d e%d\n", L, e); continue; }
            const int code = x.c1;
            const int sb1 = gguf_iq::gguf_sb_bytes(code);
            const int sb2 = gguf_iq::gguf_sb_bytes(x.c2);
            for (int which = 0; which < 2; ++which) {
                const int rows = which == 0 ? (int)IDIM : (int)LAT;
                const int cols = which == 0 ? (int)LAT : (int)IDIM;
                const int sbb = which == 0 ? sb1 : sb2;
                const uint8_t* src = which == 0 ? slab.data() : slab.data() + x.w2off;
                float* W = which == 0 ? w.data() : w2.data();
                for (int r = 0; r < rows; ++r)
                    gguf_iq::dequant_row_host(which == 0 ? code : x.c2, src + (size_t)r * (sbb * (cols / 256)),
                                              W + (size_t)r * cols, cols);
                const int src_code = which == 0 ? code : x.c2;
                // S3_K
                {
                    float* D = wd.data();
                    uint8_t* E = enc.data();
                    for (int r = 0; r < rows; ++r) {
                        const float* row = W + (size_t)r * cols;
                        uint8_t* o = E + (size_t)r * (cols / 256) * 102;
                        for (int s = 0; s < cols / 256; ++s) encode_s3k(row + s * 256, o + (size_t)s * 102);
                    }
                    for (int r = 0; r < rows; ++r) {
                        const uint8_t* o = E + (size_t)r * (cols / 256) * 102;
                        float* dr = D + (size_t)r * cols;
                        for (int s = 0; s < cols / 256; ++s) decode_s3k(o + (size_t)s * 102, dr + s * 256);
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    s3[which][src_code].add(W, D, (size_t)rows * cols);
                }
                // MXFP4
                {
                    float* D = wd.data();
                    uint8_t* E = enc.data();
                    for (int r = 0; r < rows; ++r) {
                        const float* row = W + (size_t)r * cols;
                        uint8_t* nib = E + (size_t)r * cols / 2;
                        uint8_t* sc = E + (size_t)rows * cols / 2 + (size_t)r * (cols / 32);
                        for (int s = 0; s < cols / 256; ++s) encode_mxfp4(row + s * 256, nib + s * 128, sc + s * 8);
                    }
                    for (int r = 0; r < rows; ++r) {
                        const uint8_t* nib = E + (size_t)r * cols / 2;
                        const uint8_t* sc = E + (size_t)rows * cols / 2 + (size_t)r * (cols / 32);
                        float* dr = D + (size_t)r * cols;
                        for (int s = 0; s < cols / 256; ++s) decode_mxfp4(nib + s * 128, sc + s * 8, dr + s * 256);
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    mx[which][src_code].add(W, D, (size_t)rows * cols);
                }
                // E8P
                {
                    float* D = wd.data();
                    uint8_t* E = enc.data();
                    for (int r = 0; r < rows; ++r) {
                        const float* row = W + (size_t)r * cols;
                        uint8_t* o = E + (size_t)r * (cols / 256) * 70;
                        for (int s = 0; s < cols / 256; ++s) encode_e8p(row + s * 256, o + (size_t)s * 70);
                    }
                    for (int r = 0; r < rows; ++r) {
                        const uint8_t* o = E + (size_t)r * (cols / 256) * 70;
                        float* dr = D + (size_t)r * cols;
                        for (int s = 0; s < cols / 256; ++s) decode_e8p(o + (size_t)s * 70, dr + s * 256);
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    e8[which][src_code].add(W, D, (size_t)rows * cols);
                }
            }
        }
    };
    const unsigned nthr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned i = 0; i < nthr; ++i) th.emplace_back(worker);
    for (auto& t : th) t.join();

    const char* mn[2] = {"w1[4096,768]", "w2[768,4096]"};
    std::printf("\n=== requant error: GGUF expert dequant -> native codec (weight-space SNR, dB) ===\n");
    std::printf("src-code  matrix         n     | S3_K pooled/med | MXFP4 pooled/med | E8P pooled/med\n");
    for (int w = 0; w < 2; ++w)
        for (int c = 24; c < 34; ++c) {
            if (!s3[w][c].n && !mx[w][c].n && !e8[w][c].n) continue;
            std::printf("%-8s  %-13s %5ld  |", gguf_iq::code_name(c), mn[w], s3[w][c].n);
            if (s3[w][c].n) std::printf(" %6.2f /%6.2f |", s3[w][c].pooled_snr_db(), s3[w][c].pct(0.5)); else std::printf("                 |");
            if (mx[w][c].n) std::printf(" %6.2f /%6.2f |", mx[w][c].pooled_snr_db(), mx[w][c].pct(0.5)); else std::printf("                 |");
            if (e8[w][c].n) std::printf(" %6.2f /%6.2f |", e8[w][c].pooled_snr_db(), e8[w][c].pct(0.5)); else std::printf("                 |");
            std::printf("\n");
        }
    std::printf("\n(relative L2 error = 10^(-SNR/20); requant error power ADDS to the GGUF's own\n");
    std::printf(" quantization error: SNR_total ~= -10*log10(10^(-SNR_iq/10) + 10^(-SNR_requant/10)))\n");
    return 0;
}
