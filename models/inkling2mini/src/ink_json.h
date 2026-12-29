// models/inkling2mini/src/ink_json.h - Thin namespace ink2 adapter over engine/include/strata/inkling2/minijson.hpp
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#if __has_include("strata/inkling2/minijson.hpp")
#include "strata/inkling2/minijson.hpp"
#else
#include "../../../engine/include/strata/inkling2/minijson.hpp"
#endif

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ink2 {

struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double num = 0.0;
    int64_t inum = 0;
    bool is_int = false;
    std::string s;
    std::vector<JVal> a;
    std::map<std::string, JVal> o;
    // GCC 16 hardened libstdc++: the self-referential containers instantiate only out-of-line (see minijson.hpp).
    JVal();
    ~JVal();
    JVal(const JVal&);
    JVal(JVal&&);
    JVal& operator=(const JVal&);
    JVal& operator=(JVal&&);

    int64_t i() const {
        if (t != NUM) throw std::runtime_error("JSON: expected number");
        return is_int ? inum : static_cast<int64_t>(num);
    }
    double f() const {
        if (t != NUM) throw std::runtime_error("JSON: expected number");
        return is_int ? static_cast<double>(inum) : num;
    }
    bool bv() const {
        if (t != BOOL) throw std::runtime_error("JSON: expected bool");
        return b;
    }
    const std::string& str() const {
        if (t != STR) throw std::runtime_error("JSON: expected string");
        return s;
    }
    const JVal& at(const std::string& k) const {
        if (t != OBJ) throw std::runtime_error("JSON: expected object for key " + k);
        auto it = o.find(k);
        if (it == o.end()) throw std::runtime_error("JSON: missing key " + k);
        return it->second;
    }
    const JVal* get(const std::string& k) const {
        if (t != OBJ) return nullptr;
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
    bool has(const std::string& k) const { return get(k) != nullptr; }
    const JVal& operator[](size_t idx) const {
        if (t != ARR || idx >= a.size()) throw std::runtime_error("JSON: array index out of range");
        return a[idx];
    }
};

inline JVal::JVal() = default;
inline JVal::~JVal() = default;
inline JVal::JVal(const JVal&) = default;
inline JVal::JVal(JVal&&) = default;
inline JVal& JVal::operator=(const JVal&) = default;
inline JVal& JVal::operator=(JVal&&) = default;

namespace detail {

inline JVal from_mini(strata::inkling2::JVal&& src) {
    using M = strata::inkling2::JVal;
    JVal dst;
    switch (src.kind) {
        case M::Null: dst.t = JVal::NUL; break;
        case M::Bool: dst.t = JVal::BOOL; dst.b = src.b; break;
        case M::Num:  dst.t = JVal::NUM; dst.num = src.num; dst.inum = src.inum; dst.is_int = src.is_int; break;
        case M::Str:  dst.t = JVal::STR; dst.s = std::move(src.str); break;
        case M::Arr:
            dst.t = JVal::ARR;
            dst.a.reserve(src.arr.size());
            for (auto& e : src.arr) dst.a.push_back(from_mini(std::move(e)));
            break;
        case M::Obj:
            dst.t = JVal::OBJ;
            for (auto& kv : src.obj) dst.o.emplace(std::move(kv.first), from_mini(std::move(kv.second)));
            break;
    }
    return dst;
}

}  // namespace detail

inline JVal json_parse(const std::string& text) {
    strata::inkling2::JParser jp{text.data(), text.data() + text.size()};
    jp.strict_escapes = true;
    strata::inkling2::JVal root;
    if (!jp.val(root)) throw std::runtime_error("JSON: " + jp.err);
    return detail::from_mini(std::move(root));
}

}  // namespace ink2
