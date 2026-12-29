// nemochonk_gguf_loader.inc - Direct GGUF v3 loader for NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF
// (IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS). Included by nemochonk_pack.cpp inside namespace nemochonk.
// Synthesizes canonical ncx Section 1 trunk tensors (encoding dense linears into C_S8_K so the
// existing RDNA2 NCX_RDNA2_HHS=1 rocBLAS & k_gemv_lds_tb fast paths run untouched!) while keeping
// token_embd.weight zero-copy mmap'd and all 28x512 routed experts in native GGUF IQ/K/Q8_0 format.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
// (Standard headers <atomic>, <cmath>, <cstring>, <mutex>, <thread>, <unordered_map> included by nemochonk_pack.cpp)

namespace nemochonk_gguf_detail {

struct GgufTensor {
    std::string name;
    std::vector<int64_t> dims;  // GGUF order: ne[0] = inner (K), ne[1] = outer (N)
    uint32_t ggml_type = 0;
    uint64_t rel_off = 0;
    uint64_t abs_off = 0;
};

static inline uint16_t rd_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static inline uint32_t rd_u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static inline uint64_t rd_u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline uint16_t f32_to_f16_rn(float f) {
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

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float inv_sigmoid_f32(double p) {
    if (p < 1e-12) p = 1e-12;
    if (p > 1.0 - 1e-7) p = 1.0 - 1e-7;
    return (float)std::log(p / (1.0 - p));
}

static inline void skip_kv_val(const uint8_t*& p, const uint8_t* end, uint32_t vtype, bool& ok) {
    if (!ok) return;
    auto need = [&](uint64_t n) -> bool {
        if ((uint64_t)(end - p) < n) { ok = false; return false; }
        return true;
    };
    switch (vtype) {
        case 0: case 1: case 7: if (need(1)) p += 1; return;
        case 2: case 3:         if (need(2)) p += 2; return;
        case 4: case 5: case 6: if (need(4)) p += 4; return;
        case 10: case 11: case 12: if (need(8)) p += 8; return;
        case 8: {
            if (!need(8)) return;
            uint64_t len = rd_u64(p); p += 8;
            if (need(len)) p += len;
            return;
        }
        case 9: {
            if (!need(12)) return;
            uint32_t et = rd_u32(p); p += 4;
            uint64_t cnt = rd_u64(p); p += 8;
            for (uint64_t i = 0; i < cnt && ok; ++i) skip_kv_val(p, end, et, ok);
            return;
        }
        default: ok = false; return;
    }
}

static inline bool read_str(const uint8_t*& p, const uint8_t* end, std::string& out) {
    if ((uint64_t)(end - p) < 8) return false;
    uint64_t len = rd_u64(p); p += 8;
    if ((uint64_t)(end - p) < len) return false;
    out.assign(reinterpret_cast<const char*>(p), (size_t)len);
    p += len;
    return true;
}

static inline bool read_u32_kv(const uint8_t*& p, const uint8_t* end, uint32_t vtype, uint64_t& out) {
    if (vtype == 4 && end - p >= 4) { out = rd_u32(p); p += 4; return true; }
    if (vtype == 5 && end - p >= 4) { int32_t v; std::memcpy(&v, p, 4); p += 4; out = (uint64_t)(v > 0 ? v : 0); return true; }
    if (vtype == 10 && end - p >= 8) { out = rd_u64(p); p += 8; return true; }
    if (vtype == 11 && end - p >= 8) { int64_t v; std::memcpy(&v, p, 8); p += 8; out = (uint64_t)(v > 0 ? v : 0); return true; }
    return false;
}

// Dequantize one 2D/1D GGUF tensor [rows, cols] into float vector
static inline bool dequant_tensor_f32(const uint8_t* map, const GgufTensor& gt, int64_t rows, int64_t cols,
                                      std::vector<float>& dst, std::string& err) {
    const int64_t total = rows * cols;
    dst.resize((size_t)total);
    const uint8_t* src = map + gt.abs_off;
    if (gt.ggml_type == 0) {
        std::memcpy(dst.data(), src, (size_t)total * 4);
        return true;
    }
    if (gt.ggml_type == 30) {
        for (int64_t i = 0; i < total; ++i) dst[(size_t)i] = bf16_to_f32(rd_u16(src + (size_t)i * 2));
        return true;
    }
    if (gt.ggml_type == 1) {
        for (int64_t i = 0; i < total; ++i) dst[(size_t)i] = gguf_iq::fp16_bits_to_f32(rd_u16(src + (size_t)i * 2));
        return true;
    }
    const int code = gguf_iq::code_from_ggml_type(gt.ggml_type);
    if (!gguf_iq::is_gguf_iq_code(code)) {
        err = "unsupported GGUF tensor type " + std::to_string(gt.ggml_type) + " on " + gt.name;
        return false;
    }
    if ((cols % 256) != 0) {
        err = "GGUF quantized tensor " + gt.name + " cols=" + std::to_string(cols) + " not divisible by 256";
        return false;
    }
    const uint64_t row_bytes = (uint64_t)(cols / 256) * (uint64_t)gguf_iq::gguf_sb_bytes(code);
    for (int64_t r = 0; r < rows; ++r) {
        gguf_iq::dequant_row_host(code, src + (uint64_t)r * row_bytes, dst.data() + (size_t)r * (size_t)cols, (int)cols);
    }
    return true;
}

// Encode float [rows, cols] into ncx C_S8_K (262 B per 256 weights: fp16 D, u8 u[4], i8 q[256])
static inline void encode_s8k(const float* src, int64_t n, uint8_t* dst) {
    const int64_t nsb = n / 256;
    for (int64_t s = 0; s < nsb; ++s) {
        const float* x = src + s * 256;
        uint8_t* sb = dst + s * 262;
        float amax[4] = {};
        float max_all = 0.0f;
        for (int g = 0; g < 4; ++g) {
            float m = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float a = std::fabs(x[g * 64 + i]);
                if (a > m) m = a;
            }
            amax[g] = m;
            if (m > max_all) max_all = m;
        }
        if (max_all == 0.0f) {
            std::memset(sb, 0, 262);
            continue;
        }
        const uint16_t dh = f32_to_f16_rn(max_all / 127.0f);
        std::memcpy(sb, &dh, 2);
        const float df = gguf_iq::fp16_bits_to_f32(dh);
        if (df <= 0.0f) {
            std::memset(sb, 0, 262);
            continue;
        }
        for (int g = 0; g < 4; ++g) {
            int ug = (int)std::lrintf((amax[g] / 127.0f) / df * 255.0f);
            if (amax[g] > 0.0f && ug < 1) ug = 1;
            if (ug > 255) ug = 255;
            sb[2 + g] = (uint8_t)ug;
            const float eff = df * ((float)ug * (1.0f / 255.0f));
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            for (int i = 0; i < 64; ++i) {
                int qi = (int)std::lrintf(x[g * 64 + i] * inv);
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                sb[6 + g * 64 + i] = (uint8_t)(int8_t)qi;
            }
        }
    }
}

// Encode float [rows, cols] into ncx C_MXFP4 (planar weights[N*K/2] + ue8m0[N*K/32], no FWHT)
static inline void encode_mxfp4(const float* src, int64_t n, uint8_t* dst) {
    static constexpr float kThr[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    static constexpr float kLut[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    const int64_t nblk = n / 32;
    uint8_t* wd = dst;
    uint8_t* sd = dst + (n / 2);
    for (int64_t b = 0; b < nblk; ++b) {
        const float* w = src + b * 32;
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) { const float a = std::fabs(w[i]); if (a > am) am = a; }
        int eb = am > 1e-30f ? (int)std::ceil(std::log2(am / 6.0f) + 127.0f) : 1;
        eb = std::max(1, std::min(254, eb));
        int best_e = eb;
        float best_err = 1e38f;
        uint8_t best_n[32] = {};
        for (int de = -1; de <= 1; ++de) {
            const int ec = std::max(1, std::min(254, eb + de));
            const float sc = std::ldexp(1.0f, ec - 127);
            const float inv = 1.0f / sc;
            float err = 0.0f;
            uint8_t nib[32];
            for (int i = 0; i < 32; ++i) {
                const float av = std::fabs(w[i]) * inv;
                uint8_t m = 0;
                while (m < 7 && av > kThr[m]) ++m;
                nib[i] = (uint8_t)(m | (w[i] < 0.0f ? 8u : 0u));
                const float d = w[i] - kLut[nib[i]] * sc;
                err += d * d;
            }
            if (err < best_err) { best_err = err; best_e = ec; std::memcpy(best_n, nib, 32); }
        }
        sd[b] = (uint8_t)best_e;
        for (int i = 0; i < 16; ++i) wd[b * 16 + i] = (uint8_t)(best_n[2 * i] | (best_n[2 * i + 1] << 4));
    }
}

static inline void fwht128_gguf(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float sc = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) x[i] *= sc;
}

// Encode float [rows, cols] into ncx C_S4_K (134 B/256w, FWHT-128 rotated)
static inline void encode_s4k(float* src, int64_t n, uint8_t* dst) {
    for (int64_t i = 0; i < n; i += 128) fwht128_gguf(src + i);
    const int64_t nsb = n / 256;
    for (int64_t s = 0; s < nsb; ++s) {
        const float* w = src + s * 256;
        uint8_t* out = dst + s * 134;
        float cur_s[4] = {}, amax[4] = {};
        for (int g = 0; g < 4; ++g) {
            const float* wg = w + g * 64;
            float am = 0.0f;
            for (int i = 0; i < 64; ++i) { const float a = std::fabs(wg[i]); if (a > am) am = a; }
            amax[g] = am;
            if (am <= 0.0f) { cur_s[g] = 0.0f; continue; }
            float best_clip = am, best_err = 1e38f;
            for (int k = 0; k < 13; ++k) {
                const float cand = am * (0.72f + 0.32f * (float)k / 12.0f);
                const float sc = cand / 7.5f, inv = 7.5f / cand;
                float err = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float qf = std::floor(wg[i] * inv + 8.0f);
                    qf = std::max(0.0f, std::min(15.0f, qf));
                    const float d = wg[i] - (qf - 7.5f) * sc;
                    err += d * d;
                }
                if (err < best_err) { best_err = err; best_clip = cand; }
            }
            float sc = best_clip / 7.5f;
            for (int it = 0; it < 3; ++it) {
                const float inv = 1.0f / sc;
                float num = 0.0f, den = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float qf = std::floor(wg[i] * inv + 8.0f);
                    qf = std::max(0.0f, std::min(15.0f, qf)) - 7.5f;
                    num += wg[i] * qf; den += qf * qf;
                }
                if (den > 1e-12f && num > 1e-12f) sc = num / den;
            }
            cur_s[g] = sc;
        }
        const float smax = std::max(std::max(cur_s[0], cur_s[1]), std::max(cur_s[2], cur_s[3]));
        const uint16_t dh = f32_to_f16_rn(smax);
        const float D = gguf_iq::fp16_bits_to_f32(dh);
        out[0] = (uint8_t)(dh & 0xFFu); out[1] = (uint8_t)(dh >> 8);
        uint8_t q[256];
        for (int g = 0; g < 4; ++g) {
            uint8_t u = 0;
            if (D > 0.0f && amax[g] > 0.0f) u = (uint8_t)std::max(1, std::min(255, (int)std::lround((cur_s[g] / D) * 255.0f)));
            out[2 + g] = u;
            const float eff = D * ((float)u / 255.0f), inv = eff > 0.0f ? 1.0f / eff : 0.0f;
            const float* wg = w + g * 64;
            for (int i = 0; i < 64; ++i) {
                float qi = std::floor(wg[i] * inv + 8.0f);
                q[g * 64 + i] = (uint8_t)std::max(0.0f, std::min(15.0f, qi));
            }
        }
        for (int i = 0; i < 128; ++i) out[6 + i] = (uint8_t)(q[2 * i] | (q[2 * i + 1] << 4));
    }
}

static inline void encode_trunk_matrix(int code, float* src, int64_t n, uint8_t* dst) {
    if (code == C_MXFP4) encode_mxfp4(src, n, dst);
    else if (code == C_S4_K) encode_s4k(src, n, dst);
    else encode_s8k(src, n, dst);
}

static inline int pick_gguf_trunk_code() {
    const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_GGUF_TRUNK", nullptr);
    if (!v || !v[0]) return C_S8_K;
    if (std::strcmp(v, "mx") == 0 || std::strcmp(v, "MXFP4") == 0 || std::strcmp(v, "mxfp4") == 0) return C_MXFP4;
    if (std::strcmp(v, "s4") == 0 || std::strcmp(v, "S4_K") == 0 || std::strcmp(v, "s4_k") == 0) return C_S4_K;
    return C_S8_K;
}

}  // namespace ncx_gguf_detail

bool Pack::open_gguf(std::string& err) {
    using namespace nemochonk_gguf_detail;
    const uint8_t* p = map;
    const uint8_t* end = map + size;
    if (size < 24 || std::memcmp(p, "GGUF", 4) != 0) { err = "not a GGUF file"; return false; }
    const uint32_t ver = rd_u32(p + 4);
    if (ver < 2 || ver > 3) { err = "unsupported GGUF version " + std::to_string(ver); return false; }
    const uint64_t n_tensors = rd_u64(p + 8);
    const uint64_t n_kv = rd_u64(p + 16);
    p += 24;

    uint64_t alignment = 32;
    uint64_t block_count = 40;
    uint64_t expert_count = 512;
    bool kv_ok = true;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        if (!read_str(p, end, key) || (uint64_t)(end - p) < 4) { err = "corrupt GGUF KV"; return false; }
        const uint32_t vtype = rd_u32(p); p += 4;
        if (key == "general.alignment") {
            uint64_t v = 32;
            if (!read_u32_kv(p, end, vtype, v)) { err = "bad general.alignment"; return false; }
            if (v > 0) alignment = v;
        } else if (key.size() > 12 && key.compare(key.size() - 12, 12, ".block_count") == 0) {
            uint64_t v = 0;
            if (read_u32_kv(p, end, vtype, v)) block_count = v;
            else skip_kv_val(p, end, vtype, kv_ok);
        } else if (key.size() > 13 && key.compare(key.size() - 13, 13, ".expert_count") == 0) {
            uint64_t v = 0;
            if (read_u32_kv(p, end, vtype, v)) expert_count = v;
            else skip_kv_val(p, end, vtype, kv_ok);
        } else {
            skip_kv_val(p, end, vtype, kv_ok);
        }
        if (!kv_ok) { err = "corrupt GGUF KV value at " + key; return false; }
    }

    std::unordered_map<std::string, GgufTensor> gmap;
    gmap.reserve((size_t)n_tensors * 2);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor gt;
        if (!read_str(p, end, gt.name) || (uint64_t)(end - p) < 4) { err = "corrupt GGUF tensor header"; return false; }
        const uint32_t ndim = rd_u32(p); p += 4;
        if ((uint64_t)(end - p) < (uint64_t)ndim * 8 + 12) { err = "truncated GGUF tensor info"; return false; }
        gt.dims.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) { gt.dims[d] = (int64_t)rd_u64(p); p += 8; }
        gt.ggml_type = rd_u32(p); p += 4;
        gt.rel_off = rd_u64(p); p += 8;
        gmap[gt.name] = std::move(gt);
    }

    const uint64_t hdr_off = (uint64_t)(p - map);
    const uint64_t data_off = ((hdr_off + alignment - 1) / alignment) * alignment;
    for (auto& kv : gmap) kv.second.abs_off = data_off + kv.second.rel_off;

    if (!gmap.count("token_embd.weight") || !gmap.count("hc_head_read.weight")) {
        err = "GGUF does not look like NemoChonk-Nano-95B-A7B (missing token_embd.weight / hc_head_read.weight)";
        return false;
    }

    is_gguf = true;
    n_experts = (int)expert_count;
    layer_ids.clear();
    moe_ids.clear();
    for (int lid = 0; lid < (int)block_count; ++lid) {
        layer_ids.push_back(lid);
        if (gmap.count("blk." + std::to_string(lid) + ".ffn_up_exps.weight")) moe_ids.push_back(lid);
    }

    // Constants matching NemoChonk-Nano-95B-A7B (nemochonk_main.cu:196-202)
    constexpr int64_t H = 3072, R = 3, VOCAB = 262144, LAT = 768, IDIM = 4096, DENSE_FF = 12288;
    constexpr int64_t GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
    constexpr int64_t DQ = GDP_HEADS * GDP_QK;             // 3072
    constexpr int64_t DK = GDP_HEADS * GDP_HH * GDP_QK;    // 9216
    constexpr int64_t DV = GDP_HEADS * GDP_HH * GDP_V;     // 4608
    constexpr int64_t DG = GDP_HEADS * GDP_V;              // 1536
    constexpr int64_t DD = GDP_HEADS;                      // 24
    constexpr int64_t DB = GDP_HEADS * GDP_HH;             // 72
    constexpr int64_t GDP_FUSED = DQ + DK + DV + DG + DD + DB;  // 18528
    constexpr int64_t ATT_HD = 256, ATT_HEADS = 16, IDX_HEADS = 4, IDX_HD = 128;

    // 1. Register zero-copy mmap token_embd.weight
    {
        const auto& gt = gmap.at("token_embd.weight");
        Tensor t;
        t.name = "tok_embeddings.weight";
        t.fmt = "BF16";
        t.code = C_BF16;
        t.shape = {VOCAB, H};
        t.off = gt.abs_off;
        t.bytes = (uint64_t)(VOCAB * H * 2);
        t.direct_map = true;
        index[t.name] = (int)tensors.size();
        tensors.push_back(std::move(t));
    }

    // 2. Plan every synthesized trunk tensor into one contiguous RAM buffer (parallelized build)
    struct BuildTask {
        std::string name;
        int code = 0;
        bool fwht = false;
        std::vector<int64_t> shape;
        uint64_t off = 0;
        uint64_t bytes = 0;
        enum Kind { BF16_COPY, F32_COPY, F32_HC_READ, F32_HC_WRITE, F32_HC_DIAG, F32_UNBAKE_ALOG, BF16_CONV_PERM, BF16_LATENT_UP_FOLD, S8K_SINGLE, S8K_GDP_IN } kind;
        std::string src_names[6];
        int64_t src_rows[6] = {};
    };
    std::vector<BuildTask> tasks;
    uint64_t cur_off = 0;
    auto push_task = [&](BuildTask bt) {
        bt.off = cur_off;
        bt.bytes = matrix_bytes(bt.code, (uint64_t)bt.shape[0], bt.shape.size() > 1 ? (uint64_t)bt.shape[1] : 1);
        cur_off += (bt.bytes + 255ull) & ~255ull;
        tasks.push_back(std::move(bt));
    };
    auto add_bf16 = [&](const std::string& dst, const std::string& src, int64_t r, int64_t c) {
        BuildTask bt; bt.name = dst; bt.code = C_BF16; bt.shape = {r, c}; bt.kind = BuildTask::BF16_COPY; bt.src_names[0] = src; push_task(std::move(bt));
    };
    auto add_f32 = [&](const std::string& dst, const std::string& src, int64_t n) {
        BuildTask bt; bt.name = dst; bt.code = C_F32; bt.shape = {n}; bt.kind = BuildTask::F32_COPY; bt.src_names[0] = src; push_task(std::move(bt));
    };
    auto add_hc_read = [&](const std::string& dst, const std::string& src) {
        BuildTask bt; bt.name = dst; bt.code = C_F32; bt.shape = {R}; bt.kind = BuildTask::F32_HC_READ; bt.src_names[0] = src; push_task(std::move(bt));
    };
    auto add_hc_write = [&](const std::string& dst, const std::string& src) {
        BuildTask bt; bt.name = dst; bt.code = C_F32; bt.shape = {R}; bt.kind = BuildTask::F32_HC_WRITE; bt.src_names[0] = src; push_task(std::move(bt));
    };
    auto add_hc_diag = [&](const std::string& dst, const std::string& src) {
        BuildTask bt; bt.name = dst; bt.code = C_F32; bt.shape = {R}; bt.kind = BuildTask::F32_HC_DIAG; bt.src_names[0] = src; push_task(std::move(bt));
    };
    const int trunk_code = pick_gguf_trunk_code();
    const bool trunk_fwht = (trunk_code == C_S4_K);
    if (trunk_code != C_S8_K) {
        std::fprintf(stderr, "[nemochonk] GGUF trunk encoding: %s (fwht=%d)\n",
                     trunk_code == C_MXFP4 ? "MXFP4" : "S4_K", trunk_fwht ? 1 : 0);
    }
    auto add_s8 = [&](const std::string& dst, const std::string& src, int64_t r, int64_t c) {
        BuildTask bt; bt.name = dst; bt.code = trunk_code; bt.fwht = trunk_fwht; bt.shape = {r, c}; bt.kind = BuildTask::S8K_SINGLE; bt.src_names[0] = src; push_task(std::move(bt));
    };

    add_s8("output.weight", "output.weight", VOCAB, H);
    add_bf16("norm.weight", "output_norm.weight", 1, H);
    add_f32("wide_residual_readout.read_logit", "hc_head_read.weight", R);
    tasks.back().kind = BuildTask::F32_HC_READ;

    for (int lid : layer_ids) {
        const std::string bp = "blk." + std::to_string(lid) + ".";
        const std::string lp = "layers." + std::to_string(lid) + ".";
        if (gmap.count(bp + "attn_norm.weight")) {
            add_bf16(lp + "attention_norm.weight", bp + "attn_norm.weight", 1, H);
            add_hc_read(lp + "attention_connection.reader.read_logit", bp + "hc_attn_read.weight");
            add_hc_write(lp + "attention_connection.writer.write_logit", bp + "hc_attn_write.weight");
            add_hc_diag(lp + "attention_connection.writer.discount.retention_logit", bp + "hc_attn_mix.weight");

            if (gmap.count(bp + "attn_gate.weight")) {
                // GDP layer
                BuildTask gi;
                gi.name = lp + "attention.w_gdp_in.weight";
                gi.code = trunk_code;
                gi.fwht = trunk_fwht;
                gi.shape = {GDP_FUSED, H};
                gi.kind = BuildTask::S8K_GDP_IN;
                gi.src_names[0] = bp + "attn_q.weight";    gi.src_rows[0] = DQ;
                gi.src_names[1] = bp + "attn_k.weight";    gi.src_rows[1] = DK;
                gi.src_names[2] = bp + "attn_v.weight";    gi.src_rows[2] = DV;
                gi.src_names[3] = bp + "attn_gate.weight"; gi.src_rows[3] = DG;
                gi.src_names[4] = bp + "ssm_alpha.weight"; gi.src_rows[4] = DD;
                gi.src_names[5] = bp + "ssm_beta.weight";  gi.src_rows[5] = DB;
                push_task(std::move(gi));

                add_s8(lp + "attention.wo.weight", bp + "attn_output.weight", H, DG);
                BuildTask cv;
                cv.name = lp + "attention.w_conv1d.weight";
                cv.code = C_BF16;
                cv.shape = {DQ + DK + DV, 4};
                cv.kind = BuildTask::BF16_CONV_PERM;
                cv.src_names[0] = bp + "ssm_conv1d.weight";
                push_task(std::move(cv));

                BuildTask al;
                al.name = lp + "attention.decay.A_log";
                al.code = C_F32;
                al.shape = {DD};
                al.kind = BuildTask::F32_UNBAKE_ALOG;
                al.src_names[0] = bp + "ssm_a.weight";
                push_task(std::move(al));

                add_f32(lp + "attention.decay.dt_bias", bp + "ssm_dt.bias", DD);
                add_bf16(lp + "attention.o_norm.weight", bp + "ssm_norm.weight", 1, DG);
            } else {
                // DSA layer
                add_s8(lp + "attention.wq.weight", bp + "attn_q.weight", ATT_HEADS * ATT_HD, H);
                add_bf16(lp + "attention.wk.weight", bp + "attn_k.weight", ATT_HD, H);
                add_bf16(lp + "attention.wv.weight", bp + "attn_v.weight", ATT_HD, H);
                add_s8(lp + "attention.wo.weight", bp + "attn_output.weight", H, ATT_HEADS * ATT_HD);
                add_bf16(lp + "attention.indexer.q_input_norm.weight", bp + "indexer.q_norm.weight", 1, H);
                add_bf16(lp + "attention.indexer.q_input_norm.bias", bp + "indexer.q_norm.bias", 1, H);
                add_bf16(lp + "attention.indexer.wq_b.weight", bp + "indexer.attn_q_b.weight", IDX_HEADS * IDX_HD, H);
                add_bf16(lp + "attention.indexer.wk.weight", bp + "indexer.attn_k.weight", IDX_HD, H);
                add_bf16(lp + "attention.indexer.k_norm.weight", bp + "indexer.k_norm.weight", 1, IDX_HD);
                add_bf16(lp + "attention.indexer.k_norm.bias", bp + "indexer.k_norm.bias", 1, IDX_HD);
                add_bf16(lp + "attention.indexer.weights_proj.weight", bp + "indexer.proj.weight", IDX_HEADS, H);
            }
        }

        if (gmap.count(bp + "ffn_norm.weight")) {
            add_bf16(lp + "ffn_norm.weight", bp + "ffn_norm.weight", 1, H);
            add_hc_read(lp + "ffn_connection.reader.read_logit", bp + "hc_ffn_read.weight");
            add_hc_write(lp + "ffn_connection.writer.write_logit", bp + "hc_ffn_write.weight");
            add_hc_diag(lp + "ffn_connection.writer.discount.retention_logit", bp + "hc_ffn_mix.weight");
            if (gmap.count(bp + "ffn_up.weight")) {
                add_s8(lp + "ffn.ffn.w1.weight", bp + "ffn_up.weight", DENSE_FF, H);
                add_s8(lp + "ffn.ffn.w2.weight", bp + "ffn_down.weight", H, DENSE_FF);
            } else {
                add_hc_read(lp + "shortcut_moe_reader.read_logit", bp + "hc_moe_read.weight");
                add_bf16(lp + "shortcut_moe_pre_norm.weight", bp + "ffn_pre_exp_norm.weight", 1, H);
                add_bf16(lp + "gate.weight", bp + "ffn_gate_inp.weight", n_experts, H);
                add_f32(lp + "router_biases", bp + "exp_probs_b.bias", n_experts);
                add_bf16(lp + "routed_expert_down_proj.weight", bp + "ffn_latent_down.weight", LAT, H);
                BuildTask lu;
                lu.name = lp + "routed_expert_up_proj.weight";
                lu.code = C_BF16;
                lu.shape = {H, LAT};
                lu.kind = BuildTask::BF16_LATENT_UP_FOLD;
                lu.src_names[0] = bp + "ffn_latent_up.weight";
                lu.src_names[1] = bp + "ffn_routed_norm.weight";
                push_task(std::move(lu));
                add_s8(lp + "shared_experts.w1.weight", bp + "ffn_up_shexp.weight", IDIM, H);
                add_s8(lp + "shared_experts.w2.weight", bp + "ffn_down_shexp.weight", H, IDIM);
            }
        }
    }

    gguf_trunk_buf.resize((size_t)cur_off);
    sec_off[1] = 0;
    sec_len[1] = cur_off;

    // 3. Execute trunk conversion in parallel across CPU cores
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> ok{true};
    std::string first_err;
    std::mutex err_mu;
    const unsigned n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (unsigned th = 0; th < n_threads; ++th) {
        workers.emplace_back([&]() {
            std::vector<float> tmp, tmp2;
            while (ok.load(std::memory_order_relaxed)) {
                const size_t idx = next_idx.fetch_add(1);
                if (idx >= tasks.size()) break;
                const BuildTask& bt = tasks[idx];
                uint8_t* dst = gguf_trunk_buf.data() + bt.off;
                std::string terr;
                auto fail = [&](const std::string& m) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = m;
                    ok.store(false);
                };
                if (bt.kind == BuildTask::S8K_GDP_IN) {
                    tmp.resize((size_t)(GDP_FUSED * H));
                    int64_t rpos = 0;
                    for (int s = 0; s < 6; ++s) {
                        auto it = gmap.find(bt.src_names[s]);
                        if (it == gmap.end()) { fail("missing GGUF tensor " + bt.src_names[s]); return; }
                        if (!dequant_tensor_f32(map, it->second, bt.src_rows[s], H, tmp2, terr)) { fail(terr); return; }
                        if (s == 1) {
                            // Permute attn_k rows: GGUF [n_hh, GDP_HEADS, GDP_QK] -> ncx [GDP_HEADS, n_hh, GDP_QK]
                            for (int64_t hh = 0; hh < GDP_HH; ++hh)
                                for (int64_t hd = 0; hd < GDP_HEADS; ++hd)
                                    for (int64_t qk = 0; qk < GDP_QK; ++qk) {
                                        const int64_t sr = (hh * GDP_HEADS + hd) * GDP_QK + qk;
                                        const int64_t dr = (hd * GDP_HH + hh) * GDP_QK + qk;
                                        std::memcpy(&tmp[(size_t)(rpos + dr) * H], &tmp2[(size_t)sr * H], (size_t)H * 4);
                                    }
                        } else if (s == 2) {
                            // Permute attn_v rows: GGUF [n_hh, GDP_HEADS, GDP_V] -> ncx [GDP_HEADS, n_hh, GDP_V]
                            for (int64_t hh = 0; hh < GDP_HH; ++hh)
                                for (int64_t hd = 0; hd < GDP_HEADS; ++hd)
                                    for (int64_t v = 0; v < GDP_V; ++v) {
                                        const int64_t sr = (hh * GDP_HEADS + hd) * GDP_V + v;
                                        const int64_t dr = (hd * GDP_HH + hh) * GDP_V + v;
                                        std::memcpy(&tmp[(size_t)(rpos + dr) * H], &tmp2[(size_t)sr * H], (size_t)H * 4);
                                    }
                        } else if (s == 5) {
                            // Permute ssm_beta rows: GGUF [n_hh, GDP_HEADS] -> ncx [GDP_HEADS, n_hh]
                            for (int64_t hh = 0; hh < GDP_HH; ++hh)
                                for (int64_t hd = 0; hd < GDP_HEADS; ++hd) {
                                    const int64_t sr = hh * GDP_HEADS + hd;
                                    const int64_t dr = hd * GDP_HH + hh;
                                    std::memcpy(&tmp[(size_t)(rpos + dr) * H], &tmp2[(size_t)sr * H], (size_t)H * 4);
                                }
                        } else {
                            std::memcpy(&tmp[(size_t)rpos * H], tmp2.data(), (size_t)(bt.src_rows[s] * H) * 4);
                        }
                        rpos += bt.src_rows[s];
                    }
                    encode_trunk_matrix(bt.code, tmp.data(), GDP_FUSED * H, dst);
                    continue;
                }
                auto it = gmap.find(bt.src_names[0]);
                if (it == gmap.end()) { fail("missing GGUF tensor " + bt.src_names[0]); return; }
                const int64_t rows = bt.shape[0];
                const int64_t cols = bt.shape.size() > 1 ? bt.shape[1] : 1;
                if (bt.kind == BuildTask::F32_HC_READ) {
                    if (!dequant_tensor_f32(map, it->second, 1, rows, tmp, terr)) { fail(terr); return; }
                    for (int64_t i = 0; i < rows; ++i) {
                        const float v = inv_sigmoid_f32((double)tmp[(size_t)i]);
                        std::memcpy(dst + i * 4, &v, 4);
                    }
                } else if (bt.kind == BuildTask::F32_HC_WRITE) {
                    if (!dequant_tensor_f32(map, it->second, 1, rows, tmp, terr)) { fail(terr); return; }
                    for (int64_t i = 0; i < rows; ++i) {
                        const float v = inv_sigmoid_f32((double)tmp[(size_t)i] * 0.5);
                        std::memcpy(dst + i * 4, &v, 4);
                    }
                } else if (bt.kind == BuildTask::F32_HC_DIAG) {
                    if (!dequant_tensor_f32(map, it->second, R, R, tmp, terr)) { fail(terr); return; }
                    float diag[R];
                    for (int64_t r = 0; r < R; ++r) {
                        diag[r] = inv_sigmoid_f32(((double)tmp[(size_t)(r * R + r)] - 0.9) / 0.1);
                    }
                    std::memcpy(dst, diag, sizeof(diag));
                } else if (bt.kind == BuildTask::F32_UNBAKE_ALOG) {
                    if (!dequant_tensor_f32(map, it->second, 1, rows, tmp, terr)) { fail(terr); return; }
                    for (int64_t i = 0; i < rows; ++i) {
                        const float v = std::log(std::fmax(-tmp[(size_t)i], 1e-30f));
                        std::memcpy(dst + i * 4, &v, 4);
                    }
                } else if (bt.kind == BuildTask::F32_COPY) {
                    if (!dequant_tensor_f32(map, it->second, 1, rows, tmp, terr)) { fail(terr); return; }
                    std::memcpy(dst, tmp.data(), (size_t)rows * 4);
                } else if (bt.kind == BuildTask::BF16_CONV_PERM) {
                    if (!dequant_tensor_f32(map, it->second, rows, 4, tmp, terr)) { fail(terr); return; }
                    uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                    // Q slice untouched
                    for (int64_t i = 0; i < DQ * 4; ++i) out[i] = f32_to_bf16_rn(tmp[(size_t)i]);
                    // K slice permuted: GGUF [n_hh, GDP_HEADS, GDP_QK, 4] -> ncx [GDP_HEADS, n_hh, GDP_QK, 4]
                    for (int64_t hh = 0; hh < GDP_HH; ++hh)
                        for (int64_t hd = 0; hd < GDP_HEADS; ++hd)
                            for (int64_t qk = 0; qk < GDP_QK; ++qk)
                                for (int64_t k = 0; k < 4; ++k) {
                                    const int64_t sr = DQ + ((hh * GDP_HEADS + hd) * GDP_QK + qk);
                                    const int64_t dr = DQ + ((hd * GDP_HH + hh) * GDP_QK + qk);
                                    out[dr * 4 + k] = f32_to_bf16_rn(tmp[(size_t)(sr * 4 + k)]);
                                }
                    // V slice permuted: GGUF [n_hh, GDP_HEADS, GDP_V, 4] -> ncx [GDP_HEADS, n_hh, GDP_V, 4]
                    for (int64_t hh = 0; hh < GDP_HH; ++hh)
                        for (int64_t hd = 0; hd < GDP_HEADS; ++hd)
                            for (int64_t v = 0; v < GDP_V; ++v)
                                for (int64_t k = 0; k < 4; ++k) {
                                    const int64_t sr = (DQ + DK) + ((hh * GDP_HEADS + hd) * GDP_V + v);
                                    const int64_t dr = (DQ + DK) + ((hd * GDP_HH + hh) * GDP_V + v);
                                    out[dr * 4 + k] = f32_to_bf16_rn(tmp[(size_t)(sr * 4 + k)]);
                                }
                } else if (bt.kind == BuildTask::BF16_LATENT_UP_FOLD) {
                    if (!dequant_tensor_f32(map, it->second, rows, cols, tmp, terr)) { fail(terr); return; }
                    auto nit = gmap.find(bt.src_names[1]);
                    if (nit != gmap.end()) {
                        if (!dequant_tensor_f32(map, nit->second, 1, cols, tmp2, terr)) { fail(terr); return; }
                        for (int64_t r = 0; r < rows; ++r)
                            for (int64_t c = 0; c < cols; ++c)
                                tmp[(size_t)(r * cols + c)] *= tmp2[(size_t)c];
                    }
                    uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                    for (size_t i = 0; i < (size_t)(rows * cols); ++i) out[i] = f32_to_bf16_rn(tmp[i]);
                } else if (bt.kind == BuildTask::BF16_COPY) {
                    if (!dequant_tensor_f32(map, it->second, rows, cols, tmp, terr)) { fail(terr); return; }
                    uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                    for (size_t i = 0; i < (size_t)(rows * cols); ++i) out[i] = f32_to_bf16_rn(tmp[i]);
                } else if (bt.kind == BuildTask::S8K_SINGLE) {
                    if (!dequant_tensor_f32(map, it->second, rows, cols, tmp, terr)) { fail(terr); return; }
                    encode_trunk_matrix(bt.code, tmp.data(), rows * cols, dst);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (!ok.load()) { err = first_err; return false; }

    for (const auto& bt : tasks) {
        Tensor t;
        t.name = bt.name;
        t.code = bt.code;
        t.fwht = bt.fwht;
        t.fmt = (bt.code == C_MXFP4) ? "MXFP4" : ((bt.code == C_S4_K) ? "S4_K" : ((bt.code == C_S8_K) ? "S8_K" : (bt.code == C_BF16 ? "BF16" : "F32")));
        t.shape = bt.shape;
        t.off = bt.off;
        t.bytes = bt.bytes;
        t.direct_map = false;
        index[t.name] = (int)tensors.size();
        tensors.push_back(std::move(t));
    }

    // 4. Populate routed expert directory (native GGUF IQ/K/Q8_0, zero trunk re-quantization!)
    experts.clear();
    experts.reserve(moe_ids.size() * (size_t)n_experts);
    uint64_t total_exp_bytes = 0;
    for (size_t mi = 0; mi < moe_ids.size(); ++mi) {
        const int lid = moe_ids[mi];
        const std::string bp = "blk." + std::to_string(lid) + ".";
        const auto& up_t = gmap.at(bp + "ffn_up_exps.weight");
        const auto& dn_t = gmap.at(bp + "ffn_down_exps.weight");
        const int c1 = gguf_iq::code_from_ggml_type(up_t.ggml_type);
        const int c2 = gguf_iq::code_from_ggml_type(dn_t.ggml_type);
        if (!gguf_iq::is_gguf_iq_code(c1) || !gguf_iq::is_gguf_iq_code(c2)) {
            err = "unsupported expert quant type in " + bp + " (up=" + std::to_string(up_t.ggml_type) +
                  ", down=" + std::to_string(dn_t.ggml_type) + ")";
            return false;
        }
        const uint64_t w1_bytes = matrix_bytes(c1, IDIM, LAT);
        const uint64_t w2_bytes = matrix_bytes(c2, LAT, IDIM);
        for (int e = 0; e < n_experts; ++e) {
            Expert ex;
            ex.c1 = (uint8_t)c1;
            ex.c2 = (uint8_t)c2;
            ex.flags = 0;
            ex.off = up_t.abs_off + (uint64_t)e * w1_bytes;
            ex.off2 = dn_t.abs_off + (uint64_t)e * w2_bytes;
            ex.w2off = (uint32_t)w1_bytes;
            ex.bytes = (uint32_t)(w1_bytes + w2_bytes);
            ex.lid = (uint32_t)lid;
            ex.p_hit = 1.0f / (float)n_experts;
            total_exp_bytes += ex.bytes;
            experts.push_back(ex);
        }
    }
    sec_len[4] = total_exp_bytes;
    if (const char* pf = NEMOCHONK_GETENV("STRATA_NEMOCHONK_PRIOR_FILE", nullptr); pf && pf[0]) {
        std::FILE* fp = std::fopen(pf, "rb");
        if (fp) {
            const size_t n = experts.size();
            std::vector<float> pr(n);
            if (std::fread(pr.data(), 4, n, fp) == n) {
                for (size_t i = 0; i < n; ++i) experts[i].p_hit = pr[i];
                std::fprintf(stderr, "[nemochonk] GGUF routing prior loaded: %s (%zu floats)\n", pf, n);
            } else {
                std::fprintf(stderr, "[nemochonk] GGUF routing prior short read: %s (expected %zu floats)\n", pf, n);
            }
            std::fclose(fp);
        } else {
            std::fprintf(stderr, "[nemochonk] GGUF routing prior missing: %s\n", pf);
        }
    }
    return true;
}
