// include/strata/inkling2/minijson.hpp - the shared minimal JSON reader for Inkling-2 manifests
// (objects, arrays, strings with RFC 8259 escapes/UTF-8, int64/double numbers, true/false/null).
// No external dependency.
#pragma once

#include <cerrno>
#include <cstdint>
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
    int64_t inum = 0;
    bool is_int = false;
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
    bool strict_escapes = false;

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
        const char* start = p;
        if (p < end && *p == '-') ++p;
        const char* d0 = p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p == d0) { p = start; return fail("number expected"); }
        bool flt = false;
        if (p < end && *p == '.') {
            flt = true;
            ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            flt = true;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        std::string tok(start, p);
        out.kind = JVal::Num;
        if (!flt) {
            errno = 0;
            char* e = nullptr;
            const long long iv = std::strtoll(tok.c_str(), &e, 10);
            if (e != tok.c_str() && errno != ERANGE) {
                p = start + (e - tok.c_str());
                out.is_int = true;
                out.inum = static_cast<int64_t>(iv);
                out.num = static_cast<double>(out.inum);
                return true;
            }
        }
        char* e = nullptr;
        const double v = std::strtod(tok.c_str(), &e);
        if (e == tok.c_str()) { p = start; return fail("number expected"); }
        p = start + (e - tok.c_str());
        out.is_int = false;
        out.num = v;
        out.inum = (v >= -9223372036854775808.0 && v < 9223372036854775808.0) ? static_cast<int64_t>(v) : 0;
        return true;
    }
    static bool parse_hex4(const char*& cur, const char* lim, unsigned& out) {
        if (lim - cur < 4) return false;
        unsigned cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = *cur++;
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= static_cast<unsigned>(c - 'A' + 10);
            else return false;
        }
        out = cp;
        return true;
    }
    static void append_utf8(std::string& out, unsigned cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    bool str(JVal& out) {
        if (p >= end || *p != '"') return fail("string expected");
        ++p;
        out.kind = JVal::Str;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return fail(strict_escapes ? "truncated escape" : "unterminated string");
                const char esc = *p++;
                switch (esc) {
                    case '"':  out.str.push_back('"'); break;
                    case '\\': out.str.push_back('\\'); break;
                    case '/':  out.str.push_back('/'); break;
                    case 'b':  out.str.push_back('\b'); break;
                    case 'f':  out.str.push_back('\f'); break;
                    case 'n':  out.str.push_back('\n'); break;
                    case 'r':  out.str.push_back('\r'); break;
                    case 't':  out.str.push_back('\t'); break;
                    case 'u': {
                        if (end - p < 4) {
                            if (strict_escapes) return fail("short \\u escape");
                            break;
                        }
                        unsigned cp = 0;
                        if (!parse_hex4(p, end, cp)) {
                            if (strict_escapes) return fail("bad hex in \\u");
                            break;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            unsigned lo = 0;
                            if (!parse_hex4(p, end, lo)) {
                                if (strict_escapes) return fail("bad surrogate hex");
                                break;
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out.str, cp);
                        break;
                    }
                    default:
                        if (strict_escapes) return fail("unknown escape");
                        out.str.push_back(esc);
                        break;
                }
                continue;
            }
            out.str.push_back(*p++);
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
