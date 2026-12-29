#pragma once
// Canonical-first environment lookup for Glimmer-1.5 (STRATA_GLIMMER15_* -> legacy GLIMMER_*).
// Zero STL containers, zero heap allocations, host-only C++17/20.
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace glimmer15 {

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
                std::fprintf(stderr, "[glimmer15] env %s is deprecated; use %s\n",
                             legacy, canon ? canon : "");
            }
            return v;
        }
    }
    if (used != nullptr) *used = nullptr;
    return nullptr;
}

inline const char* glimmer15_getenv(const char* canon, const char* legacy) noexcept {
    return getenv_canon(canon, legacy, nullptr, nullptr);
}

}  // namespace glimmer15

#define GLIMMER15_GETENV(canon, legacy)                                              \
    ([]() noexcept -> const char* {                                                  \
        static std::atomic<bool> _gl15_env_warned{false};                            \
        return ::glimmer15::getenv_canon((canon), (legacy), &_gl15_env_warned);      \
    }())
