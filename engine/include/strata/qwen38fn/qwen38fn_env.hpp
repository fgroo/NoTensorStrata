#pragma once
// Canonical-first environment lookup for Qwen3.8-FN (STRATA_QWEN38FN_* -> legacy FNX_*/SFNX_*/STRATA_Q36_*).
// Zero STL containers, zero heap allocations, host-only C++17/20.
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace qwen38fn {

inline const char* getenv_canon(const char* canon, const char* legacy,
                                std::atomic<bool>* warned = nullptr,
                                const char** used = nullptr) noexcept {
    if (canon != nullptr) {
        if (const char* v = std::getenv(canon)) {
            if (used != nullptr) *used = canon;
            return v;
        }
    }
    if (legacy != nullptr) {
        if (const char* v = std::getenv(legacy)) {
            if (used != nullptr) *used = legacy;
            if (warned != nullptr && !warned->exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[qwen38fn] env %s is deprecated; use %s\n",
                             legacy, canon ? canon : "");
            }
            return v;
        }
    }
    if (used != nullptr) *used = nullptr;
    return nullptr;
}

inline const char* qwen38fn_getenv(const char* canon, const char* legacy) noexcept {
    return getenv_canon(canon, legacy, nullptr, nullptr);
}

}  // namespace qwen38fn

#define QWEN38FN_GETENV(canon, legacy)                                               \
    ([]() noexcept -> const char* {                                                  \
        static std::atomic<bool> _q38fn_env_warned{false};                           \
        return ::qwen38fn::getenv_canon((canon), (legacy), &_q38fn_env_warned);      \
    }())
