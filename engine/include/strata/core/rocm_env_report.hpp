#pragma once
// include/strata/core/rocm_env_report.hpp - cross-platform (Linux + Windows) HIP/TheRock stack and fallback telemetry.
//
// Surfaces which HIP runtime library, driver/runtime versions, .kpack archives, tuning tables, and runtime workarounds
// are actually active so upgrading TheRock across Linux and Windows never hides silent fallbacks. Pure formatting/audit
// helpers have zero GPU dependency and are unit-tested on CPU.
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core::rocm_report {

struct HipStackInfo {
    bool is_windows = false;
    std::string compiled_archs;
    std::string geometry;
    std::string gcn_arch;
    int runtime_version = 0;   // hipRuntimeGetVersion (e.g. 71926494 or 70253211)
    int driver_version = 0;    // hipDriverGetVersion
    std::string hip_lib_path;  // dladdr / GetModuleFileNameA of loaded HIP runtime
    std::string kpack_path;
    std::string rocblas_tuning;
    std::string hipblaslt_tuning;
    std::string hsa_enable_sdma;
    std::string gpu_pal_sdma;
    std::string pinned_min_xfer;
    std::string dynamic_queues;
    std::string win_hip_risky;
    std::string hsa_override_gfx;   // HSA_OVERRIDE_GFX_VERSION: the driver presents the card as this arch
    bool hermetic_rocm = false;
    std::string expected_rocm_root;
};

inline std::string to_lower_copy(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

inline std::string format_hip_version(int v) {
    if (v <= 0) return "unknown";
    const int major = v / 10000000;
    const int minor = (v / 100000) % 100;
    const int patch = v % 100000;
    std::ostringstream os;
    os << major << "." << minor << "." << patch;
    return os.str();
}

inline std::vector<std::string> collect_fallbacks(const HipStackInfo& info) {
    std::vector<std::string> out;
    const std::string lib_low = to_lower_copy(info.hip_lib_path);
    const std::string arch_low = to_lower_copy(info.gcn_arch);
    const bool is_rdna1 = arch_low.rfind("gfx101", 0) == 0;
    const bool is_rdna2 = arch_low.rfind("gfx103", 0) == 0;

    if (!lib_low.empty()) {
        if (info.is_windows && lib_low.find("\\system32\\") != std::string::npos) {
            out.push_back("loaded Windows System32 HIP DLL instead of bundled/TheRock runtime (" + info.hip_lib_path + ")");
        }
    }
    if (info.hsa_enable_sdma == "0") {
        out.push_back("HSA_ENABLE_SDMA=0 disables SDMA copy engine");
    }
    if (!info.gpu_pal_sdma.empty()) {
        out.push_back("GPU_ENABLE_PAL_SDMA=" + info.gpu_pal_sdma);
    }
    if (!info.pinned_min_xfer.empty()) {
        out.push_back("GPU_PINNED_MIN_XFER_SIZE=" + info.pinned_min_xfer + " (pageable H2D staging cap)");
    }
    if (info.is_windows && !info.win_hip_risky.empty() && info.win_hip_risky != "0") {
        out.push_back("STRATA_WIN_HIP_RISKY=" + info.win_hip_risky + " unlocks risky async/overlap paths");
    }
    const int hip_minor = info.runtime_version > 0 ? ((info.runtime_version / 100000) % 100) : 0;
    const bool therock_10plus = hip_minor >= 19 || lib_low.find("therock") != std::string::npos || lib_low.find("_rocm_sdk_") != std::string::npos;
    if (therock_10plus && info.kpack_path.empty() && !info.is_windows) {
        out.push_back("TheRock 10.4+ stack active with ROCM_KPACK_PATH unset (relying on library ../.kpack lookup)");
    }
    if (info.rocblas_tuning.empty() && (is_rdna1 || is_rdna2)) {
        out.push_back(std::string("STRATA_ROCBLAS_TUNING unset on ") +
                      (is_rdna1 ? "RDNA1" : "RDNA2") + " (using default rocBLAS kernels)");
    }
    if (!info.hsa_override_gfx.empty()) {
        const std::string real = info.gcn_arch.substr(0, info.gcn_arch.find(':'));
        std::string ov_gfx = info.hsa_override_gfx;
        // Convert dotted HSA_OVERRIDE_GFX_VERSION ("10.3.0" -> "gfx1030") to match gcnArchName formatting.
        const size_t d1 = ov_gfx.find('.');
        const size_t d2 = d1 != std::string::npos ? ov_gfx.find('.', d1 + 1) : std::string::npos;
        if (d1 != std::string::npos && d2 != std::string::npos) {
            try {
                const int maj = std::stoi(ov_gfx.substr(0, d1));
                const int min = std::stoi(ov_gfx.substr(d1 + 1, d2 - d1 - 1));
                const int step = std::stoi(ov_gfx.substr(d2 + 1));
                std::ostringstream g;
                g << "gfx" << maj << std::hex << min << step;
                ov_gfx = g.str();
            } catch (...) {}
        }
        std::string note = "HSA_OVERRIDE_GFX_VERSION=" + info.hsa_override_gfx + " active (discrete RDNA2 card fallback)";
        if (!real.empty() && real == ov_gfx)
            note += " - runtime presents device as " + real;
        else if (!real.empty() && real != info.hsa_override_gfx)
            note += " - the card is " + real + ", the runtime presents it as " + info.hsa_override_gfx;
        out.push_back(note);
    }
    return out;
}

inline std::vector<std::string> collect_hermetic_violations(const HipStackInfo& info) {
    std::vector<std::string> out;
    if (!info.hermetic_rocm) return out;
    if (info.hip_lib_path.empty()) {
        out.push_back("hermetic build could not resolve loaded HIP runtime path");
        return out;
    }
    if (!info.is_windows) {
        const auto starts_with_dir = [](const std::string& p, const std::string& dir) -> bool {
            if (dir.empty()) return false;
            std::string d = dir;
            while (d.size() > 1 && d.back() == '/') d.pop_back();
            return p == d || (p.size() > d.size() && p.compare(0, d.size(), d) == 0 && p[d.size()] == '/');
        };
        if (starts_with_dir(info.hip_lib_path, "/opt/rocm") ||
            starts_with_dir(info.hip_lib_path, "/usr/lib") ||
            starts_with_dir(info.hip_lib_path, "/usr/lib64")) {
            out.push_back("system ROCm library leaked into hermetic build (" + info.hip_lib_path + ")");
        } else if (!info.expected_rocm_root.empty() && info.expected_rocm_root.rfind("$ORIGIN", 0) != 0 &&
                   !starts_with_dir(info.hip_lib_path, info.expected_rocm_root)) {
            out.push_back("loaded HIP runtime (" + info.hip_lib_path +
                          ") is outside pinned TheRock root (" + info.expected_rocm_root + ")");
        }
    } else {
        std::string norm = to_lower_copy(info.hip_lib_path);
        std::replace(norm.begin(), norm.end(), '\\', '/');
        if (norm.find("/system32/") != std::string::npos || norm.find("/syswow64/") != std::string::npos) {
            out.push_back("Windows System32 HIP DLL shadowed hermetic runtime (" + info.hip_lib_path + ")");
        }
    }
    return out;
}

inline std::string format_summary_line(const HipStackInfo& info) {
    std::ostringstream os;
    os << "strata: HIP stack: arch=" << (info.gcn_arch.empty() ? "unknown" : info.gcn_arch)
       << " compiled=" << (info.compiled_archs.empty() ? "unknown" : info.compiled_archs)
       << " geom=" << (info.geometry.empty() ? "unknown" : info.geometry)
       << " runtime=" << format_hip_version(info.runtime_version)
       << " driver=" << format_hip_version(info.driver_version)
       << " lib=" << (info.hip_lib_path.empty() ? "unknown" : info.hip_lib_path);
    return os.str();
}

inline std::string format_trace_line(const HipStackInfo& info) {
    std::ostringstream os;
    os << "strata trace: HIP env: kpack=" << (info.kpack_path.empty() ? "<unset>" : info.kpack_path)
       << " rocblas_tuning=" << (info.rocblas_tuning.empty() ? "<unset>" : info.rocblas_tuning)
       << " hipblaslt_tuning=" << (info.hipblaslt_tuning.empty() ? "<unset>" : info.hipblaslt_tuning)
       << " dynamic_queues=" << (info.dynamic_queues.empty() ? "<unset>" : info.dynamic_queues);
    return os.str();
}

inline HipStackInfo collect_from_env(bool is_windows, const char* compiled_archs, const char* geometry,
                                     const char* gcn_arch, int runtime_ver, int driver_ver, const char* hip_lib_path) {
    auto env_str = [](const char* k) -> std::string {
        const char* v = std::getenv(k);
        return v ? std::string(v) : std::string();
    };
    HipStackInfo info;
    info.is_windows = is_windows;
    info.compiled_archs = compiled_archs ? compiled_archs : "";
    info.geometry = geometry ? geometry : "";
    info.gcn_arch = gcn_arch ? gcn_arch : "";
    info.runtime_version = runtime_ver;
    info.driver_version = driver_ver;
    info.hip_lib_path = hip_lib_path ? hip_lib_path : "";
    info.kpack_path = env_str("ROCM_KPACK_PATH");
    info.rocblas_tuning = env_str("STRATA_ROCBLAS_TUNING");
    info.hipblaslt_tuning = env_str("STRATA_HIPBLASLT_TUNING");
    info.hsa_enable_sdma = env_str("HSA_ENABLE_SDMA");
    info.gpu_pal_sdma = env_str("GPU_ENABLE_PAL_SDMA");
    info.pinned_min_xfer = env_str("GPU_PINNED_MIN_XFER_SIZE");
    info.dynamic_queues = env_str("DEBUG_HIP_DYNAMIC_QUEUES");
    info.win_hip_risky = env_str("STRATA_WIN_HIP_RISKY");
    info.hsa_override_gfx = env_str("HSA_OVERRIDE_GFX_VERSION");
    return info;
}

}  // namespace strata::core::rocm_report

