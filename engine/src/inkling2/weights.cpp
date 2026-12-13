// src/inkling2/weights.cpp - M2e pack loading: meta.json geometry, index.txt tensor table,
// manifest.json types, read-only mmaps of dense.bin/experts.bin. See include/strata/inkling2/pack.hpp.
#include "strata/inkling2/pack.hpp"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include <cerrno>

#include "strata/inkling2/filemap.hpp"

namespace strata::inkling2 {
namespace {

// --- minimal JSON reader for the pack's schema-1 meta.json (objects, arrays, strings, numbers,
// bools, null). Enough structure to pull geometry + a few scalars without a dependency.
struct JValue {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JValue> arr;
    std::vector<std::pair<std::string, JValue>> obj;
    // GCC 16 hardened libstdc++: the self-referential vectors instantiate only out-of-line (see minijson.hpp).
    JValue();
    ~JValue();
    JValue(const JValue&);
    JValue(JValue&&);
    JValue& operator=(const JValue&);
    JValue& operator=(JValue&&);
    const JValue* at(const char* key) const {
        if (kind != OBJ) return nullptr;
        for (auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }

};

JValue::~JValue() = default;
JValue::JValue() = default;
JValue::JValue(const JValue&) = default;
JValue::JValue(JValue&&) = default;
JValue& JValue::operator=(const JValue&) = default;
JValue& JValue::operator=(JValue&&) = default;

struct JParser {
    const char* p;
    explicit JParser(const std::string& s) : p(s.c_str()) {}
    void ws() { while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') ++p; }
    bool value(JValue& v) {
        ws();
        if (*p == '{') return object(v);
        if (*p == '[') return array(v);
        if (*p == '"') { v.kind = JValue::STR; return string(v.str); }
        if (!strncmp(p, "true", 4)) { v.kind = JValue::BOOL; v.b = true; p += 4; return true; }
        if (!strncmp(p, "false", 5)) { v.kind = JValue::BOOL; v.b = false; p += 5; return true; }
        if (!strncmp(p, "null", 4)) { p += 4; return true; }
        return number(v);
    }
    bool number(JValue& v) {
        char* end = nullptr;
        v.num = strtod(p, &end);
        if (end == p) return false;
        v.kind = JValue::NUM;
        p = end;
        return true;
    }
    bool string(std::string& out) {
        if (*p != '"') return false;
        ++p;
        out.clear();
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) { ++p; }
            out.push_back(*p++);
        }
        if (*p != '"') return false;
        ++p;
        return true;
    }
    bool array(JValue& v) {
        v.kind = JValue::ARR;
        ++p; ws();
        if (*p == ']') { ++p; return true; }
        for (;;) {
            JValue e;
            if (!value(e)) return false;
            v.arr.push_back(std::move(e));
            ws();
            if (*p == ',') { ++p; continue; }
            if (*p == ']') { ++p; return true; }
            return false;
        }
    }
    bool object(JValue& v) {
        v.kind = JValue::OBJ;
        ++p; ws();
        if (*p == '}') { ++p; return true; }
        for (;;) {
            std::string key;
            ws();
            if (!string(key)) return false;
            ws();
            if (*p != ':') return false;
            ++p;
            JValue e;
            if (!value(e)) return false;
            v.obj.emplace_back(std::move(key), std::move(e));
            ws();
            if (*p == ',') { ++p; continue; }
            if (*p == '}') { ++p; return true; }
            return false;
        }
    }
};

std::string read_file(const std::string& path, std::string& err) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { err = "open " + path + ": " + strerror(errno); return {}; }
    std::string out;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(n);
    if (n && fread(out.data(), 1, n, f) != (size_t)n) { err = "read " + path; fclose(f); return {}; }
    fclose(f);
    return out;
}

float f16_to_f32(unsigned bits) {
    const unsigned sign = (bits >> 15) & 1, exp = (bits >> 10) & 0x1f, man = bits & 0x3ff;
    float f;
    if (exp == 0) {
        // denormal fp16 (embedding scales hit these): value = man * 2^-24
        f = (float)man * 5.9604644775390625e-08f;
        return sign ? -f : f;
    }
    const unsigned out = (sign << 31) | ((exp + 112) << 23) | (man << 13);
    std::memcpy(&f, &out, 4);
    return f;
}

#ifdef _WIN32
void* map_ro(const std::string& path, uint64_t& bytes, std::string& err, void** section) {
    return map_file_readonly(path, 0, &bytes, err, section);
}
#else
void* map_ro(const std::string& path, uint64_t& bytes, std::string& err) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "open " + path + ": " + strerror(errno); return nullptr; }
    struct stat st;
    if (fstat(fd, &st)) { err = "stat " + path; close(fd); return nullptr; }
    bytes = (uint64_t)st.st_size;
    void* m = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { err = "mmap " + path; bytes = 0; return nullptr; }
    return m;
}
#endif

}  // namespace

Pack::~Pack() {
#ifdef _WIN32
    if (dense_map_) unmap_file_readonly(dense_map_, w32_dense_section_);
    if (experts_map_) unmap_file_readonly(experts_map_, w32_experts_section_);
#else
    if (dense_map_ && dense_map_ != MAP_FAILED) munmap(dense_map_, dense_bytes_);
    if (experts_map_ && experts_map_ != MAP_FAILED) munmap(experts_map_, experts_bytes_);
#endif
}

bool Pack::load(const std::string& dir, std::string& err) {
    dir_ = dir;
    // ---- meta.json: geometry ----
    const std::string meta = read_file(dir + "/meta.json", err);
    if (meta.empty()) return false;
    JParser jp(meta);
    JValue root;
    if (!jp.value(root) || root.kind != JValue::OBJ) { err = "meta.json: parse error"; return false; }
    const JValue* g = root.at("geometry");
    if (!g || !g->at("n_layers") || !g->at("visits")) { err = "meta.json: no geometry"; return false; }
    geo_.n_layers = (int)g->at("n_layers")->num;
    if (auto* v = g->at("n_embd")) geo_.n_embd = (int)v->num;
    if (auto* v = g->at("n_vocab")) geo_.n_vocab = (int)v->num;
    if (auto* v = g->at("n_ff")) geo_.n_ff = (int)v->num;
    if (geo_.n_ff == 0) if (auto* v = g->at("n_ff_exp")) geo_.n_ff = (int)v->num;   // the converter names the expert width
    if (auto* v = g->at("n_head")) geo_.n_head = (int)v->num;
    if (auto* v = g->at("n_head_kv")) geo_.n_head_kv = (int)v->num;
    if (auto* v = g->at("head_dim")) geo_.head_dim = (int)v->num;
    if (auto* v = g->at("n_expert")) geo_.n_expert = (int)v->num;
    if (auto* v = g->at("n_used")) geo_.n_used = (int)v->num;
    if (auto* v = g->at("loop_start")) geo_.loop_start = (int)v->num;
    if (auto* v = g->at("loop_end")) geo_.loop_end = (int)v->num;
    if (auto* v = g->at("loop_passes")) geo_.loop_passes = (int)v->num;
    if (auto* v = g->at("window")) geo_.window = (int)v->num;
    if (auto* v = g->at("rms_eps")) geo_.rms_eps = (float)v->num;
    if (const auto* v = g->at("swa_per_layer"))
        for (const auto& e : v->arr) geo_.swa.push_back(e.kind == JValue::BOOL ? e.b : (e.num != 0));
    // clip/tau scalars live in the gguf_kv (inkling2.attention.*)
    if (const JValue* kv = root.at("gguf_kv")) {
        auto scalar = [&](const char* key, float& dst) {
            if (const JValue* v = kv->at(key)) dst = (float)v->num;
        };
        scalar("inkling2.attention.qk_clip", geo_.qk_clip);
        scalar("inkling2.attention.relative_clip", geo_.rel_clip);
        scalar("inkling2.attention.log_scale_alpha", geo_.log_alpha);
        scalar("inkling2.attention.log_scale_floor", geo_.log_floor);
        scalar("inkling2.attention.layer_norm_rms_epsilon", geo_.rms_eps);
        // the geometry carries no vocabulary: the reference drops the padded rows, so the logits
        // cover vocab_size_unpadded (the head keeps all vocab_size rows)
        if (auto* v = kv->at("inkling2.vocab_size_unpadded")) geo_.n_vocab = (int)v->num;
        else if (auto* v = kv->at("inkling2.vocab_size")) geo_.n_vocab = (int)v->num;
    }
    for (const auto& e : g->at("visits")->arr) {
        Visit vis;
        if (const auto* l = e.at("layer")) vis.layer = (int)l->num;
        if (const auto* l = e.at("pass")) vis.pass_ = (int)l->num;
        if (const auto* l = e.at("slot")) vis.slot = (int)l->num;
        geo_.visits.push_back(vis);
    }
    // ---- index.txt: tensor table ----
    const std::string index = read_file(dir + "/index.txt", err);
    if (index.empty()) return false;
    size_t pos = 0;
    int line_no = 0;
    while (pos < index.size()) {
        const size_t eol = index.find('\n', pos);
        const std::string line = index.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        pos = (eol == std::string::npos) ? index.size() : eol + 1;
        ++line_no;
        if (line.empty() || line[0] == '#') continue;
        // "# name file kind src_off src_bytes dst_off dst_bytes ne0 [ne1 [ne2]]" - split on whitespace
        std::vector<std::string> tok;
        size_t tp = 0;
        while (tok.size() < 11) {
            while (tp < line.size() && (line[tp] == ' ' || line[tp] == '\t')) ++tp;
            if (tp >= line.size()) break;
            const size_t s = tp;
            while (tp < line.size() && line[tp] != ' ' && line[tp] != '\t' && line[tp] != '\r') ++tp;
            tok.emplace_back(line, s, tp - s);
        }
        if (tok.size() < 8) { err = "index.txt line " + std::to_string(line_no) + ": bad record"; return false; }
        TensorRef t;
        t.name = tok[0];
        t.file = atoi(tok[1].c_str());
        t.kind = atoi(tok[2].c_str());
        t.dst_off = strtoull(tok[5].c_str(), nullptr, 10);
        t.dst_bytes = strtoull(tok[6].c_str(), nullptr, 10);
        for (size_t i = 7; i < tok.size(); ++i) t.ne.push_back(strtoull(tok[i].c_str(), nullptr, 10));
        tensors_[t.name] = t;
    }
    // ---- manifest.json: every tensor's ggml type ----
    // index.txt carries no type, and bytes alone do not tell one: the UD files quantize the
    // attention projections per tensor (Q4_K..Q8_0, IQ3_XXS, BF16) while the norms and taps are
    // F32. Reading a quantized tensor as F32 was the loader's first bug class (every test's gold
    // shared the misread, so nothing showed until the dynamic taps came out at exactly zero).
    {
        const std::string man = read_file(dir + "/manifest.json", err);
        if (man.empty()) return false;
        JParser jpm(man);
        JValue mroot;
        if (!jpm.value(mroot) || mroot.kind != JValue::OBJ) { err = "manifest.json: parse error"; return false; }
        const JValue* ts = mroot.at("tensors");
        if (!ts || ts->kind != JValue::ARR) { err = "manifest.json: no tensors"; return false; }
        for (const auto& e : ts->arr) {
            const JValue* n = e.at("name"), *ty = e.at("type_id");
            if (!n || !ty) { err = "manifest.json: tensor without name/type_id"; return false; }
            auto it = tensors_.find(n->str);
            if (it == tensors_.end() || it->second.file != 1) continue;
            it->second.type = (int)ty->num;
        }
        for (auto& [name, t] : tensors_) {
            if (t.file != 1) continue;
            // F32 has no to_float in ggml (dense_f32 copies it); every other type must be dequantizable
            if (t.ne.empty() || t.ne[0] % ggml_blck_size((ggml_type)t.type) ||
                (t.type != GGML_TYPE_F32 && !ggml_get_type_traits((ggml_type)t.type)->to_float)) {
                err = "tensor " + name + ": type " + std::to_string(t.type) + " unreadable";
                return false;
            }
            const uint64_t rows = t.numel() / t.ne[0];
            if (t.dst_bytes != rows * ggml_row_size((ggml_type)t.type, t.ne[0])) {
                err = "tensor " + name + ": " + std::to_string(t.dst_bytes) + " bytes do not match its type";
                return false;
            }
        }
    }
    // ---- data files ----
#ifdef _WIN32
    dense_map_ = map_ro(dir + "/dense.bin", dense_bytes_, err, &w32_dense_section_);
#else
    dense_map_ = map_ro(dir + "/dense.bin", dense_bytes_, err);
#endif
    if (!dense_map_) return false;
#ifdef _WIN32
    experts_map_ = map_ro(dir + "/experts.bin", experts_bytes_, err, &w32_experts_section_);
#else
    experts_map_ = map_ro(dir + "/experts.bin", experts_bytes_, err);
#endif
    if (!experts_map_) return false;
    // ---- native_experts.txt: the per-layer expert blob table ----
    {
        const std::string ne = read_file(dir + "/native_experts.txt", err);
        if (ne.empty()) return false;
        size_t pos2 = 0;
        while (pos2 < ne.size()) {
            const size_t eol = ne.find('\n', pos2);
            const std::string line = ne.substr(pos2, eol == std::string::npos ? std::string::npos : eol - pos2);
            pos2 = (eol == std::string::npos) ? ne.size() : eol + 1;
            if (line.empty() || line[0] == '#') continue;
            ExpertLayer el;
            // layer gu_type d_type offset blob_bytes gu_bytes down_bytes gu_layout (soa | raw)
            std::istringstream rec(line);
            unsigned long long gu_type = 0, d_type = 0, blob_bytes = 0, gu_bytes = 0, down_bytes = 0;
            std::string layout;
            if (!(rec >> el.layer >> gu_type >> d_type >> el.offset >> blob_bytes >> gu_bytes >> down_bytes >> layout) || layout != "raw") {
                // the expert kernels read GGUF blocks: a soa pack's planes would be read as blocks without a word of complaint
                err = "native_experts.txt: layer " + std::to_string(el.layer) + ": bad record, or gate_up not in the raw GGUF layout (convert the pack with --no-soa)";
                return false;
            }
            el.gu_type = (int)gu_type; el.d_type = (int)d_type; el.blob_bytes = blob_bytes; el.gu_bytes = gu_bytes;
            el.down_bytes = down_bytes;
            experts_.push_back(el);
        }
        if (experts_.size() != (size_t)geo_.n_layers) { err = "native_experts.txt: layer count"; return false; }
        for (const auto& el : experts_)
            if (el.offset + 128ull * el.blob_bytes > experts_bytes_) { err = "experts exceed experts.bin"; return false; }
    }

    // ---- validation: every dense tensor's extent must fit its file ----
    for (const auto& [name, t] : tensors_) {
        if (t.file != 1) continue;
        if (t.dst_off + t.dst_bytes > dense_bytes_) {
            err = "tensor " + name + " exceeds dense.bin";
            return false;
        }
    }
    return true;
}

const TensorRef* Pack::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool Pack::embedding_f32(std::vector<float>& out, std::string& err) const {
    const TensorRef* t = find("token_embd.weight");
    if (!t || !dense_map_) { err = "embedding missing"; return false; }
    static const int8_t kvals[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const size_t E = t->ne[0], rows = t->ne[1];
    const size_t blocks_per_row = E / 256;
    if (t->dst_bytes != rows * blocks_per_row * 136) { err = "embedding is not IQ4_XS-sized"; return false; }
    out.resize(rows * E);
    const unsigned char* base = (const unsigned char*)dense_map_ + t->dst_off;
    for (size_t r = 0; r < rows; ++r) {
        const unsigned char* row = base + r * blocks_per_row * 136;
        float* y = out.data() + r * E;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const unsigned char* blk = row + b * 136;
            const unsigned char* qs = blk + 8;   // d (2) + scales_h (2) + scales_l (4)
            const float d = f16_to_f32(blk[0] | (blk[1] << 8));
            const unsigned scales_h = (unsigned)blk[2] | ((unsigned)blk[3] << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk[4 + ib / 2] >> 4 * (ib % 2)) & 0xf) | (int)(((scales_h >> 2 * ib) & 3) << 4);
                const float dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[(b << 8) + ib * 32 + j] = dl * kvals[qs[ib * 16 + j] & 0xf];
                    y[(b << 8) + ib * 32 + 16 + j] = dl * kvals[qs[ib * 16 + j] >> 4];
                }
            }
        }
    }
    return true;
}

const void* Pack::dense_data(const TensorRef& t) const {
    if (t.file != 1 || !dense_map_) return nullptr;
    return (const char*)dense_map_ + t.dst_off;
}

bool Pack::embedding_row_f32(int token, float* out, std::string& err) const {
    const TensorRef* t = find("token_embd.weight");
    if (!t || !dense_map_ || t->ne.size() != 2 || token < 0 || (uint64_t)token >= t->ne[1]) { err = "embedding row"; return false; }
    ggml_get_type_traits((ggml_type)t->type)->to_float((const char*)dense_map_ + t->dst_off + (size_t)token * ggml_row_size((ggml_type)t->type, t->ne[0]),
                                                      out, (int64_t)t->ne[0]);
    return true;
}

bool Pack::dense_f32(const TensorRef& t, std::vector<float>& out, std::string& err) const {
    const void* src = dense_data(t);
    if (!src) { err = "dense_f32: " + t.name + " is not a dense tensor"; return false; }
    out.resize(t.numel());
    if (t.type == GGML_TYPE_F32) std::memcpy(out.data(), src, out.size() * sizeof(float));
    else ggml_get_type_traits((ggml_type)t.type)->to_float(src, out.data(), (int64_t)out.size());
    return true;
}

}  // namespace strata::inkling2
