#pragma once
// Canonical-first environment lookup for NemoChonk (STRATA_NEMOCHONK_* -> legacy NCX_*).
// Zero STL containers, zero heap allocations, host-only C++20.
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace nemochonk {

inline const char* getenv_canon(const char* canon, const char* legacy,
                                std::atomic<bool>* warned = nullptr) noexcept {
    if (canon != nullptr) {
        if (const char* v = std::getenv(canon)) return v;
    }
    if (legacy != nullptr) {
        if (const char* v = std::getenv(legacy)) {
            if (warned != nullptr && !warned->exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[nemochonk] env %s is deprecated; use %s\n",
                             legacy, canon ? canon : "");
            }
            return v;
        }
    }
    return nullptr;
}

inline const char* nemochonk_getenv(const char* canon, const char* legacy) noexcept {
    return getenv_canon(canon, legacy, nullptr);
}

}  // namespace nemochonk

#define NEMOCHONK_GETENV(canon, legacy)                                              \
    ([]() noexcept -> const char* {                                                  \
        static std::atomic<bool> _ncx_env_warned{false};                             \
        return ::nemochonk::getenv_canon((canon), (legacy), &_ncx_env_warned);       \
    }())
