#include "strata/core/rocm_env_report.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static bool any_contains(const std::vector<std::string>& v, const char* needle) {
    for (const auto& s : v) if (s.find(needle) != std::string::npos) return true;
    return false;
}

int main() {
    using namespace strata::core::rocm_report;

    CHECK(format_hip_version(71926494) == "7.19.26494");
    CHECK(format_hip_version(70253211) == "7.2.53211");
    CHECK(format_hip_version(0) == "unknown");

    // Linux RDNA2 runtime-override reporting without rocBLAS tuning
    HipStackInfo fb;
    fb.is_windows = false;
    fb.compiled_archs = "gfx1030";
    fb.geometry = "q4_lite";
    fb.gcn_arch = "gfx1030:xnack-";
    fb.runtime_version = 71926494;
    fb.driver_version = 71926494;
    fb.hip_lib_path = "/opt/therock/10.4.0a20261212/lib/libamdhip64.so.7";
    fb.kpack_path = "/opt/therock/10.4.0a20261212/.kpack/blas_lib_gfx1030.kpack";
    fb.hsa_enable_sdma = "0";
    const auto fb_notes = collect_fallbacks(fb);
    CHECK(any_contains(fb_notes, "HSA_ENABLE_SDMA=0"));
    CHECK(any_contains(fb_notes, "STRATA_ROCBLAS_TUNING unset"));

    const std::string line = format_summary_line(fb);
    CHECK(line.find("arch=gfx1030:xnack-") != std::string::npos);
    CHECK(line.find("runtime=7.19.26494") != std::string::npos);
    CHECK(line.find("geom=q4_lite") != std::string::npos);

    // HSA_OVERRIDE_GFX_VERSION: handles both real-runtime reported gfx1030 and pre-override gfx1031
    HipStackInfo ov;
    ov.compiled_archs = "gfx1030";
    ov.gcn_arch = "gfx1031";
    ov.runtime_version = 71926494;
    ov.hsa_override_gfx = "10.3.0";
    const auto ov_notes = collect_fallbacks(ov);
    CHECK(any_contains(ov_notes, "HSA_OVERRIDE_GFX_VERSION=10.3.0"));
    CHECK(any_contains(ov_notes, "the card is gfx1031"));

    HipStackInfo ov_same = ov;
    ov_same.gcn_arch = "gfx1030:xnack-";
    const auto ov_same_notes = collect_fallbacks(ov_same);
    CHECK(any_contains(ov_same_notes, "runtime presents device as gfx1030"));
    CHECK(!any_contains(ov_same_notes, "the card is gfx1030"));

    // Windows System32 DLL shadow detection + risky override
    HipStackInfo win;
    win.is_windows = true;
    win.gcn_arch = "gfx1030";
    win.runtime_version = 71926494;
    win.hip_lib_path = "C:\\Windows\\System32\\amdhip64_7.dll";
    win.win_hip_risky = "1";
    win.rocblas_tuning = "tools\\hip";
    const auto win_notes = collect_fallbacks(win);
    CHECK(any_contains(win_notes, "System32 HIP DLL"));
    CHECK(any_contains(win_notes, "STRATA_WIN_HIP_RISKY=1"));
    CHECK(!any_contains(win_notes, "STRATA_ROCBLAS_TUNING unset"));

    // Clean Linux TheRock 10.4+ with kpack & tuning: zero fallbacks
    HipStackInfo clean;
    clean.is_windows = false;
    clean.gcn_arch = "gfx1030";
    clean.runtime_version = 71926494;
    clean.hip_lib_path = "/opt/therock/10.4.0a20261212/lib/libamdhip64.so.7";
    clean.kpack_path = "/opt/therock/10.4.0a20261212/.kpack/blas_lib_gfx1030.kpack";
    clean.rocblas_tuning = "/repo/terminal/tools/hip/gfx1030-rocblas-5.10.0.bbbcf44c3-q4lite.txt";
    CHECK(collect_fallbacks(clean).empty());

    // RDNA1 (gfx1010/1012) must also warn when STRATA_ROCBLAS_TUNING is unset
    HipStackInfo rdna1 = clean;
    rdna1.gcn_arch = "gfx1010";
    rdna1.rocblas_tuning = "";
    const auto r1_notes = collect_fallbacks(rdna1);
    CHECK(any_contains(r1_notes, "STRATA_ROCBLAS_TUNING unset on RDNA1"));

    // Hermetic origin enforcement
    HipStackInfo non_hermetic;
    non_hermetic.is_windows = false;
    non_hermetic.hermetic_rocm = false;
    non_hermetic.hip_lib_path = "/opt/rocm/lib/libamdhip64.so.7";
    CHECK(collect_hermetic_violations(non_hermetic).empty());

    HipStackInfo leak_opt = non_hermetic;
    leak_opt.hermetic_rocm = true;
    leak_opt.expected_rocm_root = "/opt/therock/10.4.0a20261212";
    CHECK(any_contains(collect_hermetic_violations(leak_opt), "system ROCm library leaked"));

    HipStackInfo wrong_prefix;
    wrong_prefix.is_windows = false;
    wrong_prefix.hermetic_rocm = true;
    wrong_prefix.expected_rocm_root = "/opt/therock/10.4.0a20261212";
    wrong_prefix.hip_lib_path = "/opt/therock/10.3.0/lib/libamdhip64.so.7";
    CHECK(any_contains(collect_hermetic_violations(wrong_prefix), "outside pinned TheRock root"));

    HipStackInfo hermetic_ok = wrong_prefix;
    hermetic_ok.hip_lib_path = "/opt/therock/10.4.0a20261212/lib/libamdhip64.so.7";
    CHECK(collect_hermetic_violations(hermetic_ok).empty());

    HipStackInfo win_shadow;
    win_shadow.is_windows = true;
    win_shadow.hermetic_rocm = true;
    win_shadow.hip_lib_path = "C:\\Windows\\System32\\amdhip64_7.dll";
    CHECK(any_contains(collect_hermetic_violations(win_shadow), "System32 HIP DLL shadowed"));

    HipStackInfo win_ok = win_shadow;
    win_ok.hip_lib_path = "C:\\strata\\bin\\amdhip64_7.dll";
    CHECK(collect_hermetic_violations(win_ok).empty());

    if (fails == 0) std::printf("rocm_env_report_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}

