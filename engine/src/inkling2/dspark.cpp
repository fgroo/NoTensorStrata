// src/inkling2/dspark.cpp - M3b: DSpark mini-pack loading + the host-side finish() folds.
// Owns the drafter's host weights; the GPU upload and the draft kernels are M3c.

#include "strata/inkling2/dspark.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "strata/inkling2/filemap.hpp"

#include <string>
#include <vector>

namespace strata::inkling2 {

namespace {

// A minimal JSON reader for the extractor's manifest (objects, arrays, strings, numbers,
// true/false/null) - enough for the known schema, no external dependency.
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    // GCC 16 hardened libstdc++: the self-referential vectors instantiate only out-of-line (see minijson.hpp).
    JVal();
    ~JVal();
    JVal(const JVal&);
    JVal(JVal&&);
    JVal& operator=(const JVal&);
    JVal& operator=(JVal&&);
    const JVal* get(const std::string& key) const {
        for (auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

JVal::JVal() = default;
JVal::~JVal() = default;
JVal::JVal(const JVal&) = default;
JVal::JVal(JVal&&) = default;
JVal& JVal::operator=(const JVal&) = default;
JVal& JVal::operator=(JVal&&) = default;

struct JParser {
    const char* p = nullptr;
    const char* end = nullptr;
    std::string err;

    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool val(JVal& out) {
        ws();
        if (p >= end) return fail("eof");
        if (*p == '{') return object(out);
        if (*p == '[') return array(out);
        if (*p == '"') return str(out);
        if (end - p >= 4 && std::strncmp(p, "true", 4) == 0) { out.kind = JVal::Bool; out.b = true; p += 4; return true; }
        if (end - p >= 5 && std::strncmp(p, "false", 5) == 0) { out.kind = JVal::Bool; p += 5; return true; }
        if (end - p >= 4 && std::strncmp(p, "null", 4) == 0) { p += 4; return true; }
        return number(out);
    }
    bool fail(const char* why) { if (err.empty()) err = why; return false; }
    bool number(JVal& out) {
        char* e = nullptr;
        const double v = std::strtod(p, &e);
        if (e == p) return fail("number expected");
        p = e;
        out.kind = JVal::Num;
        out.num = v;
        return true;
    }
    bool str(JVal& out) {
        if (p >= end || *p != '"') return fail("string expected");
        ++p;
        out.kind = JVal::Str;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) { ++p; switch (*p) {
                case 'n': out.str += '\n'; break; case 't': out.str += '\t'; break;
                case 'u': { // keep it simple: keep the code point's low byte for ascii, drop otherwise
                    if (end - p >= 5) { out.str += (char) std::strtol(std::string(p + 1, p + 5).c_str(), nullptr, 16); p += 4; }
                    break; }
                default: out.str += *p; } ++p; continue; }
            out.str += *p++;
        }
        if (p >= end) return fail("unterminated string");
        ++p;
        return true;
    }
    bool array(JVal& out) {
        out.kind = JVal::Arr;
        ++p;
        ws();
        if (p < end && *p == ']') { ++p; return true; }
        for (;;) {
            JVal v;
            if (!val(v)) return false;
            out.arr.push_back(std::move(v));
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == ']') { ++p; return true; }
            return fail(", or ] expected");
        }
    }
    bool object(JVal& out) {
        out.kind = JVal::Obj;
        ++p;
        ws();
        if (p < end && *p == '}') { ++p; return true; }
        for (;;) {
            ws();
            JVal key;
            if (!str(key)) return false;
            ws();
            if (p >= end || *p != ':') return fail(": expected");
            ++p;
            JVal v;
            if (!val(v)) return false;
            out.obj.emplace_back(std::move(key.str), std::move(v));
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == '}') { ++p; return true; }
            return fail(", or } expected");
        }
    }
};

float f32_from_bf16(uint16_t h) {
    uint32_t f = (uint32_t) h << 16;
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}
uint16_t f16_bits_from_f32(float v) { // IEEE round-to-nearest-even, the Q8_0 scale's fp16 round-trip
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t e8 = (x >> 23) & 0xFFu;
    uint32_t man = x & 0x7FFFFFu;
    if (e8 == 0xFFu) return (uint16_t) (sign | 0x7C00u);            // inf/nan
    const int32_t e0 = (int32_t) e8 - 127 + 15;
    if (e0 >= 31) return (uint16_t) (sign | 0x7C00u);                // overflow
    if (e0 <= 0) {                                                    // subnormal or zero
        if (e0 < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e0);
        uint32_t sub = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return (uint16_t) (sign | sub);
    }
    uint32_t m10 = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u))) ++m10;      // round to nearest even
    int32_t e = e0;
    if (m10 == 0x400u) { m10 = 0; if (++e >= 31) return (uint16_t) (sign | 0x7C00u); }
    return (uint16_t) (sign | ((uint32_t) e << 10) | (m10 & 0x3FFu));
}
float f32_from_f16_bits(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const int32_t exp = (h >> 10) & 31;
    const uint32_t man = h & 1023;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { // subnormal: normalize
            int e = -1;
            uint32_t m = man;
            while (!(m & 1024)) { m <<= 1; --e; }
            f = sign | ((uint32_t) (127 - 14 + e) << 23) | ((m & 1023) << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);
    } else {
        f = sign | ((uint32_t) (exp - 15 + 127) << 23) | (man << 13);
    }
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}

// The 2-bit screening copy of one Q8_0 matrix, Basalt's head_proxy layout (pack_group with the
// UNSHRINK fit). `q8` is rows x n_in in Q8_0 blocks; the copy's row r reads source row
// screen_token_of(r). Zero rows past the source (masked when scored).
int level_of(float w, float sh) {
    int l = (int) std::floor(w / sh + 2.0f);
    return l < 0 ? 0 : (l > 3 ? 3 : l);
}

uint16_t fit_group(const float* w, float& sh_out) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    float best_s = amax / 1.5f, best_e = std::numeric_limits<float>::infinity();
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const uint16_t s16 = f16_bits_from_f32(s);
        const float sh = f32_from_f16_bits(s16);
        float e = 0.f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level_of(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    uint16_t hs = f16_bits_from_f32(best_s);
    const float sh = f32_from_f16_bits(hs);
    sh_out = sh;
    // UNSHRINK: the least-squares copy scores near-best rows low; half the full correction
    // (the stored scale scaled by sqrt(w.w / w.w_hat)) keeps the draft probability honest.
    float ww = 0.f, wr = 0.f;
    for (int l = 0; l < 32; ++l) {
        const float r = ((float) level_of(w[l], sh) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.f) hs = f16_bits_from_f32(sh * std::sqrt(ww / wr));
    return hs;
}

DsparkScreen build_screen(const uint8_t* q8, int64_t rows, int n_in) {
    DsparkScreen sc;
    sc.rows = rows;
    sc.tiles = (rows + 31) / 32;
    sc.n_in = n_in;
    const int64_t nw4 = n_in / 64;
    sc.bytes.assign((size_t) sc.tiles * nw4 * 32 * 20, 0);
    uint32_t* words = (uint32_t*) sc.bytes.data();
    uint32_t* scales = words + (size_t) sc.tiles * nw4 * 32 * 4;

    std::vector<float> w(32);
    for (int64_t tile = 0; tile < sc.tiles; ++tile)
        for (int w4 = 0; w4 < nw4; ++w4)
            for (int lane = 0; lane < 32; ++lane) {
                // Basalt's unit order: ((tile * nw4 + w4) * 32 + lane), the lane fastest
                const int64_t row = tile * 32 + lane;
                const int64_t tok = DsparkWeights::screen_token_of(row, sc.tiles);
                const size_t unit = (size_t) ((tile * nw4 + w4) * 32 + lane);
                if (tok >= rows) continue;                  // past the source: stays zero
                const uint8_t* src = q8 + (size_t) tok * (n_in / 32) * 34;
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * w4 + h;               // group of 32 weights
                    const uint8_t* blk = src + (size_t) g * 34;
                    const float d = f32_from_f16_bits(*(const uint16_t*) blk);
                    for (int l = 0; l < 32; ++l) w[l] = d * (float) (int8_t) blk[2 + l];
                    float sh;
                    const uint16_t hs = fit_group(w.data(), sh);
                    uint32_t wd[2] = {0u, 0u};
                    for (int c = 0; c < 2; ++c)
                        for (int ii = 0; ii < 4; ++ii)
                            for (int bb = 0; bb < 4; ++bb)
                                wd[c] |= (uint32_t) level_of(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
                    words[unit * 4 + 2 * h] = wd[0];
                    words[unit * 4 + 2 * h + 1] = wd[1];
                    uint32_t sh16 = scales[unit];
                    if (h == 0) sh16 = (sh16 & 0xFFFF0000u) | hs;
                    else sh16 = (sh16 & 0x0000FFFFu) | ((uint32_t) hs << 16);
                    scales[unit] = sh16;
                }
            }
    return sc;
}

} // namespace

DsparkWeights::~DsparkWeights() {
#ifdef _WIN32
    if (map_) unmap_file_readonly(map_, w32_section_);
#else
    if (map_) munmap(map_, blob_bytes_);
#endif
}

bool DsparkWeights::load(const std::string& dir, std::string& err) {
    if (loaded()) { err = "dspark: already loaded"; return false; }
    const std::string mp = dir + "/manifest.json";
#ifdef _WIN32
    std::string text;
    if (!read_whole_file(mp, text, err)) { err = "dspark: cannot read " + mp; return false; }
#else
    int fd = open(mp.c_str(), O_RDONLY);
    if (fd < 0) { err = "dspark: cannot open " + mp; return false; }
    std::string text;
    struct stat st{};
    if (fstat(fd, &st) == 0 && st.st_size > 0) text.resize((size_t) st.st_size);
    if (text.empty() || read(fd, text.data(), text.size()) != (ssize_t) text.size()) {
        close(fd);
        err = "dspark: cannot read " + mp;
        return false;
    }
    close(fd);
#endif

    JParser jp{text.data(), text.data() + text.size()};
    JVal root;
    if (!jp.val(root) || root.kind != JVal::Obj) { err = "dspark: bad manifest.json: " + jp.err; return false; }
    const JVal* geo = root.get("geometry");
    const JVal* blob = root.get("blob");
    const JVal* ts = root.get("tensors");
    if (!geo || !blob || !ts || ts->kind != JVal::Arr) { err = "dspark: manifest lacks geometry/blob/tensors"; return false; }

    const JVal* hmc = geo->get("has_markov_context");
    const bool new_head = hmc && ((hmc->kind == JVal::Num && hmc->num != 0) ||
                                  (hmc->kind == JVal::Bool && hmc->b));
    new_head_ = new_head;

    struct GeomCheck { const char* key; double want; };
    static const GeomCheck checks[] = {
        {"n_layers", kDsLayers}, {"block_rows", kDsBlock}, {"markov_rank", kDsRank},
        {"width", kDsWidth}, {"n_heads", 24}, {"n_kv_heads", 8}, {"head_dim", 128},
    };
    for (const auto& c : checks) {
        const JVal* v = geo->get(c.key);
        if (!v || v->kind != JVal::Num || v->num != c.want) {
            err = std::string("dspark: geometry.") + c.key + " drifted from the verified census";
            return false;
        }
    }
    {   // the window: 1024 (the old head) or 1025 (the markov-context head: the block uses the
        // anchor's window)
        const JVal* v = geo->get("swa_window");
        if (!v || v->kind != JVal::Num || (v->num != 1024 && v->num != 1025)) {
            err = "dspark: geometry.swa_window drifted from the verified census";
            return false;
        }
        swa_window_ = (int64_t) v->num;
    }
    for (const auto& c : checks) {
        const JVal* v = geo->get(c.key);
        if (!v || v->kind != JVal::Num || v->num != c.want) {
            err = std::string("dspark: geometry.") + c.key + " drifted from the verified census";
            return false;
        }
    }
    const JVal* taps = geo->get("taps");
    static const double want_taps[4] = {5, 23, 41, 48};
    if (!taps || taps->kind != JVal::Arr || taps->arr.size() != 4) { err = "dspark: geometry.taps malformed"; return false; }
    for (int i = 0; i < 4; ++i)
        if (taps->arr[i].num != want_taps[i]) { err = "dspark: geometry.taps drifted"; return false; }
    const JVal* nv = geo->get("n_vocab");
    if (nv && nv->kind == JVal::Num && nv->num > 0) n_vocab_ = (int64_t) nv->num;

    const JVal* bfile = blob->get("file");
    const JVal* bbytes = blob->get("bytes");
    if (!bfile || bfile->kind != JVal::Str || !bbytes || bbytes->kind != JVal::Num) {
        err = "dspark: blob entry malformed";
        return false;
    }
    blob_bytes_ = (uint64_t) bbytes->num;

    tensors_.clear();
    tensors_.reserve(ts->arr.size());
    for (const JVal& t : ts->arr) {
        const JVal* name = t.get("name");
        const JVal* type = t.get("type");
        const JVal* dims = t.get("dims");
        const JVal* off = t.get("offset");
        const JVal* bytes = t.get("bytes");
        if (!name || !type || !dims || !off || !bytes || name->kind != JVal::Str ||
            dims->kind != JVal::Arr || off->kind != JVal::Num || bytes->kind != JVal::Num) {
            err = "dspark: tensor entry malformed";
            return false;
        }
        DsparkTensor dt;
        dt.name = name->str;
        dt.type = type->str;
        for (const JVal& d : dims->arr) dt.dims.push_back((uint64_t) d.num);
        dt.offset = (uint64_t) off->num;
        dt.bytes = (uint64_t) bytes->num;
        if (dt.offset + dt.bytes > blob_bytes_) { err = "dspark: tensor exceeds the blob: " + dt.name; return false; }
        tensors_.push_back(std::move(dt));
    }
    const unsigned want_tensors = new_head_ ? 58 : 54;
    if (tensors_.size() != want_tensors) {
        err = "dspark: expected the drafter's " + std::to_string(want_tensors) + " tensors, found " +
              std::to_string(tensors_.size());
        return false;
    }
    // The tensors the head math reads must exist with the shapes the math assumes. The old head:
    // the hidden-out gate (dspark_fuse/hidden_out/norm). The markov-context head: the master's
    // dspark.cpp ignores joint_proj (its shape {n_embd+2R, 3R} never matches the file's [5120, 768])
    // and the ctx tensors - the head is the plain chain bias = w2 . w1[prev].
    auto shape_of = [&](const char* name, std::initializer_list<uint64_t> want) -> bool {
        const DsparkTensor* t = nullptr;
        for (const auto& c : tensors_)
            if (c.name == name) { t = &c; break; }
        if (!t) { err = std::string("dspark: ") + name + " missing"; return false; }
        if (t->dims.size() != want.size()) { err = std::string("dspark: ") + name + " rank drifted"; return false; }
        size_t i = 0;
        for (uint64_t w : want)
            if (t->dims[i++] != w) { err = std::string("dspark: ") + name + " shape drifted"; return false; }
        return true;
    };
    if (new_head_) {
        if (!shape_of("markov_w1.weight", {(uint64_t) kDsRank, (uint64_t) n_vocab_}) ||
            !shape_of("markov_w2.weight", {(uint64_t) kDsRank, (uint64_t) n_vocab_})) {
            return false;
        }
    } else if (!shape_of("dspark_fuse.weight", {4, 4}) ||
        !shape_of("dspark_hidden_out.weight", {(uint64_t) kDsRank, (uint64_t) kDsWidth}) ||
        !shape_of("dspark_hidden_out.bias", {(uint64_t) kDsWidth}) ||
        !shape_of("joint_proj.weight", {(uint64_t) (2 * kDsRank + 2 * kDsWidth), (uint64_t) kDsRnn}) ||
        !shape_of("markov_w1.weight", {(uint64_t) kDsRank, (uint64_t) n_vocab_})) {
        return false;
    }

    const std::string bp = dir + "/" + bfile->str;
#ifdef _WIN32
    void* m = map_file_readonly(bp, blob_bytes_, nullptr, err, &w32_section_);
    if (!m) { err = "dspark: " + err; return false; }
#else
    fd = open(bp.c_str(), O_RDONLY);
    if (fd < 0) { err = "dspark: cannot open " + bp; return false; }
    struct stat bs{};
    if (fstat(fd, &bs) != 0 || (uint64_t) bs.st_size != blob_bytes_) {
        close(fd);
        err = "dspark: " + bp + " is not the manifest's blob size";
        return false;
    }
    void* m = mmap(nullptr, blob_bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { err = "dspark: mmap failed for " + bp; return false; }
#endif
    map_ = m;
    blob_ = (const uint8_t*) m;
    return true;
}

const DsparkTensor* DsparkWeights::find(const std::string& name) const {
    for (const auto& t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

bool dspark_markov_chain_host(const float* w1, const float* w2, int64_t rank, int64_t n_vocab,
                              int64_t anchor, int n_blocks, int block_drafts, const float* base,
                              float* cols_out, int64_t* prev_out) {
    if (!w1 || !w2 || !base || !cols_out) return false;
    if (rank <= 0 || n_vocab <= 0 || n_blocks <= 0 || block_drafts <= 1) return false;
    if (anchor < 0 || anchor >= n_vocab) return false;
    std::vector<int64_t> prev((size_t) n_blocks, anchor);
    std::vector<float> w1_prev((size_t) rank);
    // slot 0 (the bonus anchor, sample_from_anchor=0) passes through unbiased
    for (int b = 0; b < n_blocks; ++b)
        for (int v = 0; v < n_vocab; ++v)
            cols_out[((size_t) b * block_drafts + 0) * (size_t) n_vocab + v] =
                base[((size_t) b * block_drafts + 0) * (size_t) n_vocab + v];
    for (int i = 1; i < block_drafts; ++i) {
        for (int b = 0; b < n_blocks; ++b) {
            const int64_t p = prev[(size_t) b];
            for (int r = 0; r < rank; ++r) w1_prev[(size_t) r] = w1[(size_t) p * rank + r];
            float best = -INFINITY;
            int64_t best_v = 0;
            for (int v = 0; v < n_vocab; ++v) {
                const float* w2row = w2 + (size_t) v * rank;
                float dot = 0.f;
                for (int r = 0; r < rank; ++r) dot += w2row[r] * w1_prev[r];
                const float col = base[((size_t) b * block_drafts + i) * (size_t) n_vocab + v] + dot;
                cols_out[((size_t) b * block_drafts + i) * (size_t) n_vocab + v] = col;
                if (col > best) { best = col; best_v = v; }
            }
            prev[(size_t) b] = best_v;
            if (prev_out) prev_out[(size_t) b * block_drafts + i] = best_v;
        }
    }
    return true;
}

bool DsparkWeights::finish(const uint8_t* head_q8, int64_t n_rows, std::string& err) {
    if (!loaded()) { err = "dspark: finish() before load()"; return false; }
    if (finished_) return true;
    if (n_rows <= 0 || (n_rows & 31)) { err = "dspark: finish() needs a positive multiple of 32 head rows"; return false; }

    // alpha: softmax over each fuse row's 4 targets, in double (dspark.cpp:241).
    const DsparkTensor* fuse = find("dspark_fuse.weight");
    const float* fv = (const float*) (blob_ + fuse->offset);
    for (int j = 0; j < kDsMixes; ++j) {
        double m = fv[j * kDsTargets];
        for (int k = 1; k < kDsTargets; ++k) m = std::max(m, (double) fv[j * kDsTargets + k]);
        double z = 0;
        for (int k = 0; k < kDsTargets; ++k) z += std::exp((double) fv[j * kDsTargets + k] - m);
        for (int k = 0; k < kDsTargets; ++k)
            alpha[j * kDsTargets + k] = (float) (std::exp((double) fv[j * kDsTargets + k] - m) / z);
    }

    // The joint_proj column split (split_rnn_kernel, dspark.cu:547): cols [0..2R) -> w_sp,
    // [2R..2R+W) -> w_h, [2R+W..2R+2W) -> w_f, BF16 copied verbatim.
    const DsparkTensor* jp = find("joint_proj.weight");
    const uint16_t* jw = (const uint16_t*) (blob_ + jp->offset);
    constexpr int kIn = 2 * kDsRank + 2 * kDsWidth;
    w_sp.resize((size_t) kDsRnn * 2 * kDsRank);
    w_h.resize((size_t) kDsRnn * kDsWidth);
    w_f.resize((size_t) kDsRnn * kDsWidth);
    for (int o = 0; o < kDsRnn; ++o) {
        const uint16_t* src = jw + (size_t) o * kIn;
        std::memcpy(&w_sp[(size_t) o * 2 * kDsRank], src, 2 * kDsRank * 2);
        std::memcpy(&w_h[(size_t) o * kDsWidth], src + 2 * kDsRank, kDsWidth * 2);
        std::memcpy(&w_f[(size_t) o * kDsWidth], src + 2 * kDsRank + kDsWidth, kDsWidth * 2);
    }

    // The folds over the target's head. hidden_out.weight is BF16 [rank, width] in GGUF order
    // (ne0 = rank fastest): as a math matrix W[e][r] = blob[e * rank + r]. fold[v][r] =
    // sum_e hd[v][e] * W[e][r] quantized to Q8_0 per 32-block row; fold_b[v] = hd[v] . b.
    const DsparkTensor* ow = find("dspark_hidden_out.weight");
    const uint16_t* w16 = (const uint16_t*) (blob_ + ow->offset);
    const DsparkTensor* ob = find("dspark_hidden_out.bias");
    const float* b = (const float*) (blob_ + ob->offset);

    fold.assign((size_t) n_rows * (kDsRank / 32) * 34, 0);
    fold_b.assign((size_t) n_rows, 0.f);
    fold_rows = n_rows;
    std::vector<float> hd(kDsWidth);
    std::vector<float> acc(kDsRank);
    for (int64_t v = 0; v < n_rows; ++v) {
        const uint8_t* row = head_q8 + (size_t) v * (kDsWidth / 32) * 34;
        for (int blk = 0; blk < kDsWidth / 32; ++blk) {
            const float d = f32_from_f16_bits(*(const uint16_t*) (row + blk * 34));
            for (int l = 0; l < 32; ++l) hd[blk * 32 + l] = d * (float) (int8_t) row[blk * 34 + 2 + l];
        }
        for (int r = 0; r < kDsRank; ++r) acc[r] = 0.f;
        float fb = 0.f;
        for (int e = 0; e < kDsWidth; ++e) {
            const float h = hd[e];
            fb += h * b[e];
            const uint16_t* wrow = w16 + (size_t) e * kDsRank;
            for (int r = 0; r < kDsRank; ++r) acc[r] += h * f32_from_bf16(wrow[r]);
        }
        fold_b[v] = fb;
        uint8_t* out = fold.data() + (size_t) v * (kDsRank / 32) * 34;
        for (int blk = 0; blk < kDsRank / 32; ++blk) {
            float m = 0.f;
            for (int l = 0; l < 32; ++l) m = std::max(m, std::fabs(acc[blk * 32 + l]));
            const float d = m / 127.f;
            *(uint16_t*) (out + blk * 34) = f16_bits_from_f32(d);
            const float inv = m > 0.f ? 127.f / m : 0.f;
            for (int l = 0; l < 32; ++l) {
                float q = acc[blk * 32 + l] * inv;
                q = q < -127.f ? -127.f : (q > 127.f ? 127.f : q);
                out[blk * 34 + 2 + l] = (uint8_t) (int8_t) std::nearbyint(q);
            }
        }
    }

    finished_ = true;

    // The screening copies: the head (n_in = width) and the folds (n_in = rank), plus fold_b in
    // the screen's row order (dspark_screen_order: by_row[r] = by_token[token_of(r)], 0 past n).
    head_sc = build_screen(head_q8, n_rows, kDsWidth);
    fold_sc = build_screen(fold.data(), n_rows, kDsRank);
    fold_bp.assign((size_t) fold_sc.tiles * 32, 0.f);
    for (int64_t r = 0; r < (int64_t) fold_sc.tiles * 32; ++r) {
        const int64_t tok = screen_token_of(r, fold_sc.tiles);
        fold_bp[r] = tok < n_rows ? fold_b[tok] : 0.f;
    }
    return true;
}

bool DsparkDeviceWeights::upload(const DsparkWeights& w, strata::core::PoolDeviceOps* ops, std::string& err) {
    if (!ops) { err = "dspark: device upload needs device ops"; return false; }
    if (!w.loaded() || !w.finished()) { err = "dspark: upload needs a finished host set"; return false; }
    if (up()) { err = "dspark: device set already uploaded"; return false; }

    auto put = [&](void** dst, const void* src, uint64_t n, const char* what) -> bool {
        if (n == 0) return true;
        uint8_t* p = ops->device_alloc(n);
        if (!p) { err = std::string("dspark: device alloc failed for ") + what; return false; }
        ops->host_to_device_async(p, src, n, nullptr);
        *dst = p;
        bytes += n;
        return true;
    };

    layer.resize(kDsLayers);
    for (int l = 0; l < kDsLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const DsparkTensor* t;
        auto name = [&](const char* suffix) { return p + suffix; };
        struct E { const char* suffix; void** dst; };
        const E entries[] = {
            {"attn_q.weight", (void**) &layer[l].wq}, {"attn_k.weight", (void**) &layer[l].wk},
            {"attn_v.weight", (void**) &layer[l].wv}, {"attn_output.weight", (void**) &layer[l].wo},
            {"ffn_gate.weight", (void**) &layer[l].gate}, {"ffn_up.weight", (void**) &layer[l].up},
            {"ffn_down.weight", (void**) &layer[l].down},
            {"attn_k_ctx.weight", (void**) &layer[l].k_ctx}, {"attn_v_ctx.weight", (void**) &layer[l].v_ctx},
            {"attn_norm.weight", (void**) &layer[l].attn_norm}, {"ffn_norm.weight", (void**) &layer[l].post_norm},
            {"dflare_norm.weight", (void**) &layer[l].dflare_norm},
            {"attn_q_norm.weight", (void**) &layer[l].q_norm}, {"attn_k_norm.weight", (void**) &layer[l].k_norm},
            {"attn_k_ctx_norm.weight", (void**) &layer[l].k_ctx_norm},
        };
        for (const E& e : entries) {
            t = w.find(name(e.suffix));
            if (!t) { err = "dspark: " + name(e.suffix) + " missing"; return false; }
            if (!put(e.dst, w.data(*t), t->bytes, e.suffix)) return false;
        }
    }
    const DsparkTensor* t;
    if (!(t = w.find("dspark_norm.weight")) || !put((void**) &norm, w.data(*t), t->bytes, "norm")) return false;
    if (!(t = w.find("mask_embd.weight")) || !put((void**) &mask, w.data(*t), t->bytes, "mask")) return false;
    if (!(t = w.find("output_norm.weight")) || !put((void**) &markov_norm, w.data(*t), t->bytes, "output_norm")) return false;
    if (!(t = w.find("joint_proj.bias")) || !put((void**) &rnn_b, w.data(*t), t->bytes, "joint_proj.bias")) return false;
    if (!(t = w.find("dspark_hidden_out.bias")) || !put((void**) &out_b, w.data(*t), t->bytes, "hidden_out.bias")) return false;
    if (!(t = w.find("dspark_hidden_out.weight")) || !put((void**) &out_w, w.data(*t), t->bytes, "hidden_out.weight")) return false;
    // finish() products
    if (!put((void**) &alpha, w.alpha, sizeof(w.alpha), "alpha")) return false;
    if (!put((void**) &w_sp, w.w_sp.data(), w.w_sp.size() * 2, "w_sp")) return false;
    if (!put((void**) &w_h, w.w_h.data(), w.w_h.size() * 2, "w_h")) return false;
    if (!put((void**) &w_f, w.w_f.data(), w.w_f.size() * 2, "w_f")) return false;
    if (!put((void**) &fold, w.fold.data(), w.fold.size(), "fold")) return false;
    if (!put((void**) &fold_b, w.fold_b.data(), w.fold_b.size() * 4, "fold_b")) return false;
    if (!put((void**) &fold_bp, w.fold_bp.data(), w.fold_bp.size() * 4, "fold_bp")) return false;
    if (!put((void**) &head_sc, w.head_sc.bytes.data(), w.head_sc.bytes.size(), "head_sc")) return false;
    if (!put((void**) &fold_sc, w.fold_sc.bytes.data(), w.fold_sc.bytes.size(), "fold_sc")) return false;
    fold_rows = w.fold_rows;
    ops->device_synchronize();
    return true;
}

void DsparkDeviceWeights::free(strata::core::PoolDeviceOps* ops) {
    if (!ops) return;
    for (auto& ly : layer) {
        ops->device_free((uint8_t*) ly.wq); ops->device_free((uint8_t*) ly.wk);
        ops->device_free((uint8_t*) ly.wv); ops->device_free((uint8_t*) ly.wo);
        ops->device_free((uint8_t*) ly.gate); ops->device_free((uint8_t*) ly.up);
        ops->device_free((uint8_t*) ly.down);
        ops->device_free((uint8_t*) ly.k_ctx); ops->device_free((uint8_t*) ly.v_ctx);
        ops->device_free((uint8_t*) ly.attn_norm); ops->device_free((uint8_t*) ly.post_norm);
        ops->device_free((uint8_t*) ly.dflare_norm);
        ops->device_free((uint8_t*) ly.q_norm); ops->device_free((uint8_t*) ly.k_norm);
        ops->device_free((uint8_t*) ly.k_ctx_norm);
    }
    layer.clear();
    ops->device_free((uint8_t*) norm); ops->device_free((uint8_t*) mask);
    ops->device_free((uint8_t*) markov_norm); ops->device_free((uint8_t*) rnn_b);
    ops->device_free((uint8_t*) out_b); ops->device_free((uint8_t*) alpha);
    ops->device_free((uint8_t*) fold_b); ops->device_free((uint8_t*) fold_bp);
    ops->device_free((uint8_t*) w_sp); ops->device_free((uint8_t*) w_h); ops->device_free((uint8_t*) w_f);
    ops->device_free((uint8_t*) out_w);
    ops->device_free(fold); ops->device_free(head_sc); ops->device_free(fold_sc);
    bytes = 0;
}

DsparkScreen dspark_build_screen(const uint8_t* q8, int64_t rows, int n_in) {
    return build_screen(q8, rows, n_in);
}

} // namespace strata::inkling2
