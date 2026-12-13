// include/strata/inkling2/minijson.hpp - the drafter mini-packs' manifest reader: objects, arrays,
// strings, numbers, true/false/null. Enough for the extractor's schema, no external dependency.
// (Extracted verbatim from dspark.cpp's anonymous namespace; dspark keeps its own copy.)
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::inkling2 {

struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    // GCC 16's hardened libstdc++ requires complete element types where the old one deferred them:
    // the self-referential vectors instantiate only at the out-of-line special members below.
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

inline JVal::JVal() = default;
inline JVal::~JVal() = default;
inline JVal::JVal(const JVal&) = default;
inline JVal::JVal(JVal&&) = default;
inline JVal& JVal::operator=(const JVal&) = default;
inline JVal& JVal::operator=(JVal&&) = default;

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

inline bool jbool(const JVal* v, bool dflt = false) {
    if (!v) return dflt;
    if (v->kind == JVal::Bool) return v->b;
    if (v->kind == JVal::Num) return v->num != 0;
    return dflt;
}

}  // namespace strata::inkling2
