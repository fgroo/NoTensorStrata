#pragma once
// Canonical-first environment lookup for Inkling-2-Mini (STRATA_INKLING2MINI_* -> legacy alias).
// Zero STL containers, zero heap allocations, host-only C++17/20.
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::inkling2mini {

inline const char* getenv_canon(const char* canon, const char* legacy,
                                std::atomic<bool>* warned = nullptr) noexcept {
    if (canon != nullptr) {
        if (const char* v = std::getenv(canon)) return v;
    }
    if (legacy != nullptr) {
        if (const char* v = std::getenv(legacy)) {
            if (warned != nullptr && !warned->exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[inkling2mini] env %s is deprecated; use %s\n",
                             legacy, canon ? canon : "");
            }
            return v;
        }
    }
    return nullptr;
}

inline const char* inkling2mini_getenv(const char* canon, const char* legacy) noexcept {
    return getenv_canon(canon, legacy, nullptr);
}

}  // namespace strata::inkling2mini

#define INKLING2MINI_GETENV(canon, legacy)                                                 \
    ([]() noexcept -> const char* {                                                        \
        static std::atomic<bool> _ik2m_env_warned{false};                                  \
        return ::strata::inkling2mini::getenv_canon((canon), (legacy), &_ik2m_env_warned); \
    }())
