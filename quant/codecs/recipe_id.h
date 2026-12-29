// quant/codecs/recipe_id.h - Quantization recipe identifier enum and helpers.
//
// Header-only and GPU-safe (__host__ __device__ when compiled by NVCC/HIPCC,
// plain inline constexpr C++17 otherwise). No heap allocations or STL dependencies.
#pragma once

#include <cstdint>

#ifndef STRATA_HD
#  if defined(__CUDACC__) || defined(__HIPCC__)
#    define STRATA_HD __host__ __device__
#  else
#    define STRATA_HD
#  endif
#endif

namespace strata::quant {

enum class RecipeId : uint8_t {
    STOCK = 0,
    GSQ_RCO = 1,
    UNSLOTH = 2,
    DEMONQUANTS = 3,
};

STRATA_HD constexpr const char* recipe_id_name(RecipeId id) {
    switch (id) {
        case RecipeId::STOCK:       return "stock";
        case RecipeId::GSQ_RCO:     return "gsq_rco";
        case RecipeId::UNSLOTH:     return "unsloth";
        case RecipeId::DEMONQUANTS: return "demonquants";
        default:                    return "stock";
    }
}

namespace detail {

STRATA_HD constexpr char recipe_norm_char(char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
    if (c == '-') return '_';
    return c;
}

STRATA_HD constexpr bool recipe_str_eq_norm(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (recipe_norm_char(*a) != recipe_norm_char(*b)) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

}  // namespace detail

STRATA_HD constexpr bool parse_recipe_id(const char* s, RecipeId* out) {
    if (s == nullptr || s[0] == '\0' || out == nullptr) return false;
    if (detail::recipe_str_eq_norm(s, "stock")) {
        *out = RecipeId::STOCK;
        return true;
    }
    if (detail::recipe_str_eq_norm(s, "gsq_rco")) {
        *out = RecipeId::GSQ_RCO;
        return true;
    }
    if (detail::recipe_str_eq_norm(s, "unsloth")) {
        *out = RecipeId::UNSLOTH;
        return true;
    }
    if (detail::recipe_str_eq_norm(s, "demonquants") ||
        detail::recipe_str_eq_norm(s, "demon_quants")) {
        *out = RecipeId::DEMONQUANTS;
        return true;
    }
    return false;
}

STRATA_HD constexpr RecipeId parse_recipe_id_or_stock(const char* s) {
    RecipeId id = RecipeId::STOCK;
    return parse_recipe_id(s, &id) ? id : RecipeId::STOCK;
}

}  // namespace strata::quant
