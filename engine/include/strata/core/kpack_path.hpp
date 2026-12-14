#pragma once
// #5060: unified cross-platform (Linux + Windows) kpack discovery for ROCm/TheRock builds whose libraries
// load device code from .kpack archives instead of embedding kernels in fatbins.
//
// Searches package-local <base>/kpack, <base>/.kpack, and TheRock sibling <base>/../.kpack (as well as
// <base>/rocm/.kpack on Windows packages), sorted by filename and joined with ':' on POSIX or ';' on Windows.
// Sets ROCM_KPACK_PATH before the first HIP/rocBLAS call when unset; an explicit caller value always wins.
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace strata::core::kpack_path {

inline constexpr char kPathListSep =
#if defined(_WIN32)
    ';';
#else
    ':';
#endif

// Collect sorted regular "*.kpack" files from the first candidate kpack directory under `pkg_dir`.
// Checked in priority order: `<pkg_dir>/kpack`, `<pkg_dir>/.kpack`, `<pkg_dir>/../.kpack`, `<pkg_dir>/rocm/.kpack`.
inline std::string list_for(const std::string& pkg_dir) {
    if (pkg_dir.empty()) return "";
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base(pkg_dir);
    const fs::path parent = base.parent_path();
    const fs::path candidates[] = {
        base / "kpack",
        base / ".kpack",
        parent.empty() ? fs::path() : parent / ".kpack",
        base / "rocm" / ".kpack",
    };
    for (const fs::path& dir : candidates) {
        if (dir.empty() || !fs::is_directory(dir, ec)) continue;
        std::vector<std::string> names;
        for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) continue;
            const std::string n = entry.path().filename().string();
            if (n.size() <= 6 || n[0] == '.' || n.compare(n.size() - 6, 6, ".kpack") != 0) continue;
            names.push_back(n);
        }
        if (names.empty()) continue;
        std::sort(names.begin(), names.end());
        std::string out;
        for (const auto& n : names) {
            if (!out.empty()) out.push_back(kPathListSep);
            out += (dir / n).string();
        }
        return out;
    }
    return "";
}

// The folder of the running program ("" when it cannot be read).
inline std::string exe_dir() {
#if defined(_WIN32)
    char buf[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return "";
    return std::filesystem::path(buf).parent_path().string();
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    std::string p(buf, (size_t) n);
    const size_t s = p.rfind('/');
    return s == std::string::npos ? std::string() : p.substr(0, s);
#endif
}

// Sets ROCM_KPACK_PATH for this process when the caller set none and a candidate kpack directory holds archives.
// Returns the value it set, "" when it set nothing. Call it before the first HIP call.
inline std::string apply(const std::string& pkg_dir) {
    if (std::getenv("ROCM_KPACK_PATH") != nullptr) return "";
    const std::string v = list_for(pkg_dir);
    if (v.empty()) return "";
#if defined(_WIN32)
    _putenv_s("ROCM_KPACK_PATH", v.c_str());
#else
    setenv("ROCM_KPACK_PATH", v.c_str(), 0);
#endif
    return v;
}

}  // namespace strata::core::kpack_path
