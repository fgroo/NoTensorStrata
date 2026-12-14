// #5060: unified Linux + Windows ROCM_KPACK_PATH resolution (include/strata/core/kpack_path.hpp).
#include "strata/core/kpack_path.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void touch(const fs::path& p) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << "x";
}

static void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

int main() {
    namespace kp = strata::core::kpack_path;
    const fs::path root = fs::temp_directory_path() / "strata_kpack_path_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    // missing or empty folder: nothing
    CHECK(kp::list_for((root / "missing").string()).empty());
    CHECK(kp::list_for("").empty());
    set_env_var("ROCM_KPACK_PATH", nullptr);
    CHECK(kp::apply(root.string()).empty());
#if !defined(_WIN32)
    CHECK(std::getenv("ROCM_KPACK_PATH") == nullptr);
#endif

    // empty kpack folder: nothing
    const fs::path kdir = root / "kpack";
    fs::create_directories(kdir);
    CHECK(kp::list_for(root.string()).empty());

    // package kpack/ archives: sorted, platform-joined, skipping hidden/dirs/non-kpack
    touch(kdir / "blas_lib_gfx1031.kpack");
    touch(kdir / "blas_lib_gfx1030.kpack");
    touch(kdir / "README.txt");
    touch(kdir / ".hidden.kpack");
    fs::create_directories(kdir / "sub.kpack");
    const std::string want = (kdir / "blas_lib_gfx1030.kpack").string() + kp::kPathListSep +
                             (kdir / "blas_lib_gfx1031.kpack").string();
    CHECK(kp::list_for(root.string()) == want);

    // apply sets it when unset, respects existing override
    CHECK(kp::apply(root.string()) == want);
    CHECK(std::getenv("ROCM_KPACK_PATH") != nullptr && std::string(std::getenv("ROCM_KPACK_PATH")) == want);
    set_env_var("ROCM_KPACK_PATH", "/somewhere/mine.kpack");
    CHECK(kp::apply(root.string()).empty());
    CHECK(std::string(std::getenv("ROCM_KPACK_PATH")) == "/somewhere/mine.kpack");
    set_env_var("ROCM_KPACK_PATH", nullptr);

    // TheRock <pkg>/../.kpack layout (when exe sits in <therock>/bin)
    const fs::path therock_bin = root / "therock" / "bin";
    const fs::path therock_kpack = root / "therock" / ".kpack";
    fs::create_directories(therock_bin);
    touch(therock_kpack / "fft_lib_gfx1030.kpack");
    CHECK(kp::list_for(therock_bin.string()) == (therock_kpack / "fft_lib_gfx1030.kpack").string());

    // running exe dir readable
    CHECK(!kp::exe_dir().empty());

    fs::remove_all(root, ec);
    if (fails == 0) std::printf("kpack_path_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
