// engine/src/inkling2mini/hip/ink_hip_blaslt.hpp
// Dynamic zero-link-dependency hipBLASLt wrapper for high-TFLOP Tensile BF16/FP16 GEMM on AMD RDNA3/3.5/4.
// Loads libhipblaslt.{dll,so.1,so} at runtime; cleanly falls back to native Wave32 WMMA/fdot2 kernels if unavailable.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "../../../../engine/src/prefill/rocblas_tuning.hpp"
#include "../inkling2mini_env.hpp"
#include "strata/core/rocblas_lib_hash.hpp"
#include "strata/hip_uma_guard.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace strata::inkling2::hip {

// Parse STRATA_INK_ROCBLAS as a strict numeric toggle ("0"/"1"/...).
// Returns false for empty strings and filesystem path overrides (file or directory).
inline bool parse_rocblas_toggle(const char* val, bool& enabled_out) noexcept {
    if (!val || !*val) return false;
    while (*val == ' ' || *val == '\t') ++val;
    if (!*val) return false;
    char* end = nullptr;
    const long v = std::strtol(val, &end, 10);
    if (end == val) return false;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return false;
    enabled_out = (v != 0);
    return true;
}

// Resolve ordered Inkling rocBLAS HHS tuning table candidates:
//   1. STRATA_INK_ROCBLAS direct file or directory override (when non-numeric)
//   2. STRATA_INK_ROCBLAS_TUNING (file or dir) and STRATA_ROCBLAS_TUNING (dir only)
//   3. Canonical rocblas_v2 candidate paths with family_name="inkling2mini"
//      (models/inkling2mini/tables/<fn> across 0..6 parents before terminal/tools/hip/<fn> and tools/hip/<fn>,
//       tools/tensile/<fn>, and CWD-relative fallbacks)
inline std::vector<std::filesystem::path> collect_inkling_hhs_candidates(
    const std::string& arch,
    const std::string& ver,
    const std::string& os_tag,
    const std::filesystem::path& exe_dir,
    const char* ink_rocblas_env = std::getenv("STRATA_INK_ROCBLAS"),
    const char* ink_tuning_env = std::getenv("STRATA_INK_ROCBLAS_TUNING"),
    const char* shared_tuning_env = INKLING2MINI_GETENV("STRATA_GEMM_ROCBLAS_TUNING", "STRATA_ROCBLAS_TUNING")) {
    namespace fs = std::filesystem;
    const std::vector<std::string> fnames =
        strata::gemm::rocblas_v2::build_table_filenames(arch, ver, os_tag, "-inkling");
    std::vector<fs::path> candidates;
    auto push_unique = [&](const fs::path& p) {
        if (p.empty()) return;
        for (const auto& existing : candidates) {
            if (existing == p) return;
        }
        candidates.push_back(p);
    };
    auto push_env_path = [&](const char* val, bool allow_file) {
        if (!val || !*val) return;
        const fs::path p(val);
        std::error_code ec;
        if (fs::is_directory(p, ec)) {
            for (const auto& fn : fnames) push_unique(p / fn);
        } else if (allow_file) {
            push_unique(p);
        } else {
            for (const auto& fn : fnames) push_unique(p / fn);
        }
    };

    bool unused_toggle = true;
    if (ink_rocblas_env && *ink_rocblas_env && !parse_rocblas_toggle(ink_rocblas_env, unused_toggle)) {
        push_env_path(ink_rocblas_env, /*allow_file=*/true);
    }
    push_env_path(ink_tuning_env, /*allow_file=*/true);
    push_env_path(shared_tuning_env, /*allow_file=*/false);

    strata::gemm::rocblas_v2::CandidateSpec spec;
    spec.family_suffix = "-inkling";
    spec.family_env = nullptr;
    spec.shared_env = nullptr;
    spec.shared_env_allows_file = false;
    spec.include_tensile_dirs = true;
    spec.max_parent_levels = 6;
    spec.include_cwd_relative = true;
    spec.family_name = "inkling2mini";
    for (const auto& c : strata::gemm::rocblas_v2::collect_candidate_paths(
             spec, arch, ver, os_tag, exe_dir)) {
        push_unique(c);
    }
    return candidates;
}

// Tiny FP16/BF16 conversion kernels for RDNA2 dynamic rocBLAS HHS path (zero spills)
__global__ void __launch_bounds__(256) k_rb_f16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        _Float16 h = __builtin_bit_cast(_Float16, src[i]);
        dst[i] = static_cast<float>(h);
    }
}

__global__ void __launch_bounds__(256) k_rb_bf16_to_f16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = __builtin_bit_cast(float, static_cast<uint32_t>(src[i]) << 16);
        const _Float16 h = static_cast<_Float16>(v);
        dst[i] = __builtin_bit_cast(uint16_t, h);
    }
}

// ABI-exact minimal C definitions matching ROCm hipblaslt.h + hip/library_types.h + hipblas-common.h
struct DynBlasLtAlgo {
    uint8_t data[16]{};
    size_t max_workspace_bytes = 0;
};

struct DynBlasLtHeurResult {
    DynBlasLtAlgo algo{};
    size_t workspaceSize = 0;
    int32_t state = 0;
    float wavesCount = 1.0f;
    int reserved[4]{};
};

class HipBlasLtRunner {
public:
    static constexpr int kTypeF32  = 0;   // HIP_R_32F
    static constexpr int kTypeF16  = 2;   // HIP_R_16F
    static constexpr int kTypeBF16 = 14;  // HIP_R_16BF
    static constexpr int kOpN      = 111; // HIPBLAS_OP_N
    static constexpr int kOpT      = 112; // HIPBLAS_OP_T
    static constexpr int kCompF32  = 2;   // HIPBLAS_COMPUTE_32F
    static constexpr int kAttrTransA = 0;
    static constexpr int kAttrTransB = 1;
    static constexpr int kPrefMaxWs  = 1;

    ~HipBlasLtRunner() { release(); }

    bool is_rocblas() const noexcept { return use_rocblas_; }

    bool init(bool is_uma, strata::hip_uma::AmdGen gen) noexcept {
        release();
        is_uma_ = is_uma;
        if (gen == strata::hip_uma::AmdGen::Unknown) {
            return false;
        }
        if (gen == strata::hip_uma::AmdGen::Rdna2) {
            bool enable_rb = true;
            if (const char* env = std::getenv("STRATA_INK_ROCBLAS")) {
                (void)parse_rocblas_toggle(env, enable_rb);
            }
            if (!enable_rb) return false;
#ifdef _WIN32
            rb_lib_ = static_cast<void*>(LoadLibraryA("rocblas.dll"));
#else
            rb_lib_ = dlopen("librocblas.so.5.10", RTLD_LAZY | RTLD_LOCAL);
            if (!rb_lib_) rb_lib_ = dlopen("librocblas.so.5", RTLD_LAZY | RTLD_LOCAL);
            if (!rb_lib_) rb_lib_ = dlopen("librocblas.so", RTLD_LAZY | RTLD_LOCAL);
#endif
            if (!rb_lib_) return false;
            auto rsym = [&](const char* name) -> void* {
#ifdef _WIN32
                return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(rb_lib_), name));
#else
                return dlsym(rb_lib_, name);
#endif
            };
            rb_create_     = reinterpret_cast<FnRbCreate>(rsym("rocblas_create_handle"));
            rb_destroy_    = reinterpret_cast<FnRbDestroy>(rsym("rocblas_destroy_handle"));
            rb_set_stream_ = reinterpret_cast<FnRbSetStream>(rsym("rocblas_set_stream"));
            rb_gemm_ex_    = reinterpret_cast<FnRbGemmEx>(rsym("rocblas_gemm_ex"));
            rb_get_ver_          = reinterpret_cast<FnRbGetVer>(rsym("rocblas_get_version_string"));
            rb_set_atomics_mode_ = reinterpret_cast<FnRbSetAtomicsMode>(rsym("rocblas_set_atomics_mode"));
            if (!rb_create_ || !rb_destroy_ || !rb_set_stream_ || !rb_gemm_ex_) {
                release();
                return false;
            }
            if (rb_create_(&rb_handle_) != 0 || !rb_handle_) {
                release();
                return false;
            }
            // Forbid non-deterministic GlobalSplitU/atomic FP accumulation (rocblas_atomics_not_allowed = 0).
            if (rb_set_atomics_mode_) {
                (void)rb_set_atomics_mode_(rb_handle_, 0);
            }
            load_inkling_hhs_table();
            // Pre-allocate scratch up front so the expert arena planner sees exact VRAM use
            // (40 MiB w16 covers SWA qkvrg 8576x2304 FP16 without mid-run reallocation)
            (void)strata::hip_uma::alloc_gpu_buffer(rb_w16_, 40ULL << 20, is_uma_);
            (void)strata::hip_uma::alloc_gpu_buffer(rb_x16_, 8ULL << 20, is_uma_);
            (void)strata::hip_uma::alloc_gpu_buffer(rb_y16_, 16ULL << 20, is_uma_);
            use_rocblas_ = true;
            ready_ = true;
            return true;
        }
        // Default ON for RDNA4 (gfx120x, tuned ROCm 7 Tensile BF16->FP32); default OFF for RDNA3/3.5
        // (native Wave32 k_bf16_wmma_bf16_64x128 + fdot2<8> beats Windows/ROCm gfx1151 Tensile by +26-42%).
        // Override explicitly via STRATA_HIPBLASLT=1 or STRATA_HIPBLASLT=0.
        bool enable = (gen == strata::hip_uma::AmdGen::Rdna4);
        if (const char* env = INKLING2MINI_GETENV("STRATA_INKLING2MINI_HIPBLASLT", "STRATA_HIPBLASLT")) {
            enable = (std::atoi(env) != 0);
        }
        if (!enable) return false;

#ifdef _WIN32
        lib_ = static_cast<void*>(LoadLibraryA("libhipblaslt.dll"));
        if (!lib_) lib_ = static_cast<void*>(LoadLibraryA("hipblaslt.dll"));
#else
        lib_ = dlopen("libhipblaslt.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) lib_ = dlopen("libhipblaslt.so", RTLD_LAZY | RTLD_LOCAL);
#endif
        if (!lib_) return false;

        auto sym = [&](const char* name) -> void* {
#ifdef _WIN32
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib_), name));
#else
            return dlsym(lib_, name);
#endif
        };

        fn_create_           = reinterpret_cast<FnCreate>(sym("hipblasLtCreate"));
        fn_destroy_          = reinterpret_cast<FnDestroy>(sym("hipblasLtDestroy"));
        fn_md_create_        = reinterpret_cast<FnMdCreate>(sym("hipblasLtMatmulDescCreate"));
        fn_md_destroy_       = reinterpret_cast<FnMdDestroy>(sym("hipblasLtMatmulDescDestroy"));
        fn_md_set_           = reinterpret_cast<FnMdSet>(sym("hipblasLtMatmulDescSetAttribute"));
        fn_ml_create_        = reinterpret_cast<FnMlCreate>(sym("hipblasLtMatrixLayoutCreate"));
        fn_ml_destroy_       = reinterpret_cast<FnMlDestroy>(sym("hipblasLtMatrixLayoutDestroy"));
        fn_pref_create_      = reinterpret_cast<FnPrefCreate>(sym("hipblasLtMatmulPreferenceCreate"));
        fn_pref_destroy_     = reinterpret_cast<FnPrefDestroy>(sym("hipblasLtMatmulPreferenceDestroy"));
        fn_pref_set_         = reinterpret_cast<FnPrefSet>(sym("hipblasLtMatmulPreferenceSetAttribute"));
        fn_get_heur_         = reinterpret_cast<FnGetHeur>(sym("hipblasLtMatmulAlgoGetHeuristic"));
        fn_matmul_           = reinterpret_cast<FnMatmul>(sym("hipblasLtMatmul"));

        if (!fn_create_ || !fn_destroy_ || !fn_md_create_ || !fn_md_destroy_ || !fn_md_set_ ||
            !fn_ml_create_ || !fn_ml_destroy_ || !fn_pref_create_ || !fn_pref_destroy_ ||
            !fn_pref_set_ || !fn_get_heur_ || !fn_matmul_) {
            release();
            return false;
        }
        if (fn_create_(&handle_) != 0 || !handle_) {
            release();
            return false;
        }
        if (fn_pref_create_(&pref_) != 0 || !pref_) {
            release();
            return false;
        }
        ws_bytes_ = 32ULL << 20;
        if (strata::hip_uma::alloc_gpu_buffer(ws_, ws_bytes_, is_uma) != hipSuccess) {
            ws_bytes_ = 8ULL << 20;
            if (strata::hip_uma::alloc_gpu_buffer(ws_, ws_bytes_, is_uma) != hipSuccess) {
                ws_bytes_ = 0;
            }
        }
        // ROCm 10.2.0 hipBLASLt 1.5.0: clamp workspace size to UINT32_MAX to avoid 32-bit internal offset overflow.
        if (ws_bytes_ > static_cast<size_t>(UINT32_MAX)) ws_bytes_ = static_cast<size_t>(UINT32_MAX);
        const uint64_t max_ws = static_cast<uint64_t>(ws_bytes_);
        (void)fn_pref_set_(pref_, kPrefMaxWs, &max_ws, sizeof(max_ws));
        ready_ = true;
        return true;
    }

    bool ready() const noexcept { return ready_; }

    // One-time warmup inside backend init(): pays the ~600ms lazy Tensile library load at startup
    // instead of the user's first prompt TTFT, and pre-caches common trunk (M, N, K) shapes!
    void warmup(bool is_uma, hipStream_t stream) noexcept {
        if (!ready_) return;
        strata::hip_uma::GpuBuffer da, db, dc;
        if (strata::hip_uma::alloc_gpu_buffer(da, 64u * 64u * 2u, is_uma) == hipSuccess &&
            strata::hip_uma::alloc_gpu_buffer(db, 64u * 64u * 2u, is_uma) == hipSuccess &&
            strata::hip_uma::alloc_gpu_buffer(dc, 64u * 64u * 4u, is_uma) == hipSuccess) {
            (void)hipMemsetAsync(da.dev_ptr, 0, da.bytes, stream);
            (void)hipMemsetAsync(db.dev_ptr, 0, db.bytes, stream);
            if (use_rocblas_) {
                // Mandatory 64x64x64 algo_standard warmup before any algo_solution_index call
                const float alpha = 1.0f, beta = 0.0f;
                if (rb_set_stream_(rb_handle_, stream) == 0) {
                    (void)rb_gemm_ex_(
                        rb_handle_, kRbOpT, kRbOpN,
                        64, 64, 64, &alpha,
                        da.dev_ptr, kRbTypeF16, 64,
                        db.dev_ptr, kRbTypeF16, 64,
                        &beta,
                        dc.dev_ptr, kRbTypeF16, 64,
                        dc.dev_ptr, kRbTypeF16, 64,
                        kRbTypeF32, kRbAlgoStd, 0, 0);
                }
            } else {
                (void)gemm_bf16_f32(reinterpret_cast<const uint16_t*>(da.dev_ptr),
                                    reinterpret_cast<const uint16_t*>(db.dev_ptr),
                                    reinterpret_cast<float*>(dc.dev_ptr),
                                    64, 64, 64, stream, 1.0f);
            }
            (void)hipStreamSynchronize(stream);
        }
        strata::hip_uma::free_gpu_buffer(da);
        strata::hip_uma::free_gpu_buffer(db);
        strata::hip_uma::free_gpu_buffer(dc);
    }

    // Row-major Y[M, N] = alpha * (X[M, K] @ W[N, K]^T) via column-major Y^T[N, M] = alpha * ((W^T)^T[N, K] @ X^T[K, M])
    bool gemm_tn(int in_type, int out_type,
                 const void* W_nk, const void* X_mk, void* Y_mn,
                 int M, int N, int K, hipStream_t stream, float alpha = 1.0f) noexcept {
        if (!ready_ || M <= 0 || N <= 0 || K <= 0) return false;
        const PlanKey key{in_type, out_type, M, N, K};
        auto it = cache_.find(key);
        if (it == cache_.end()) {
            CachedPlan cp{};
            if (build_plan(key, cp)) {
                it = cache_.emplace(key, cp).first;
            } else {
                cp.valid = false;
                it = cache_.emplace(key, cp).first;
            }
        }
        const CachedPlan& plan = it->second;
        if (!plan.valid) return false;

        const float beta = 0.0f;
        const int32_t st = fn_matmul_(
            handle_, plan.md,
            &alpha,
            W_nk, plan.ad,
            X_mk, plan.bd,
            &beta,
            Y_mn, plan.cd,
            Y_mn, plan.dd,
            &plan.algo,
            ws_.dev_ptr, ws_bytes_,
            stream);
        return st == 0;
    }

    bool gemm_bf16_f32(const uint16_t* W_nk, const uint16_t* X_mk, float* Y_mn,
                       int M, int N, int K, hipStream_t stream, float alpha = 1.0f) noexcept {
        if (!ready_ || M <= 0 || N <= 0 || K <= 0) return false;
        if (use_rocblas_) {
            if (M < 128 || K < 256 || N < 256) return false;
            const auto* row = rb_hhs_loaded_ ? rb_hhs_table_.closest(N, K, N, M) : nullptr;
            if (!row && N < 1024) return false;
            const size_t nw = static_cast<size_t>(N) * K;
            const size_t nx = static_cast<size_t>(M) * K;
            if (!ensure_buf(rb_w16_, nw * 2u) || !ensure_buf(rb_x16_, nx * 2u)) return false;
            uint16_t* w16 = reinterpret_cast<uint16_t*>(rb_w16_.dev_ptr);
            uint16_t* x16 = reinterpret_cast<uint16_t*>(rb_x16_.dev_ptr);
            k_rb_bf16_to_f16<<<static_cast<unsigned>((nw + 255u) / 256u), 256, 0, stream>>>(W_nk, w16, nw);
            k_rb_bf16_to_f16<<<static_cast<unsigned>((nx + 255u) / 256u), 256, 0, stream>>>(X_mk, x16, nx);
            return gemm_f16_f32(w16, x16, Y_mn, M, N, K, stream, alpha);
        }
        return gemm_tn(kTypeBF16, kTypeF32, W_nk, X_mk, Y_mn, M, N, K, stream, alpha);
    }

    bool gemm_f16_f32(const void* W_nk, const void* X_mk, float* Y_mn,
                      int M, int N, int K, hipStream_t stream, float alpha = 1.0f) noexcept {
        if (!ready_ || M <= 0 || N <= 0 || K <= 0) return false;
        if (use_rocblas_) {
            if (M < 4) return false;
            const size_t ny = static_cast<size_t>(M) * N;
            if (!ensure_buf(rb_y16_, ny * 2u)) return false;
            const float beta = 0.0f;
            if (rb_set_stream_(rb_handle_, stream) != 0) return false;
            const auto* row = rb_hhs_loaded_ ? rb_hhs_table_.closest(N, K, N, M) : nullptr;
            int32_t st = -1;
            if (row && row->tuned && row->solution != 0) {
                st = rb_gemm_ex_(
                    rb_handle_,
                    kRbOpT, kRbOpN,
                    N, M, K,
                    &alpha,
                    W_nk, kRbTypeF16, K,
                    X_mk, kRbTypeF16, K,
                    &beta,
                    rb_y16_.dev_ptr, kRbTypeF16, N,
                    rb_y16_.dev_ptr, kRbTypeF16, N,
                    kRbTypeF32,
                    kRbAlgoSol,
                    row->solution, 0);
            }
            if (st != 0) {
                st = rb_gemm_ex_(
                    rb_handle_,
                    kRbOpT, kRbOpN,
                    N, M, K,
                    &alpha,
                    W_nk, kRbTypeF16, K,
                    X_mk, kRbTypeF16, K,
                    &beta,
                    rb_y16_.dev_ptr, kRbTypeF16, N,
                    rb_y16_.dev_ptr, kRbTypeF16, N,
                    kRbTypeF32,
                    kRbAlgoStd,
                    0, 0);
            }
            if (st != 0) return false;
            k_rb_f16_to_f32<<<static_cast<unsigned>((ny + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(rb_y16_.dev_ptr), Y_mn, ny);
            return true;
        }
        return gemm_tn(kTypeF16, kTypeF32, W_nk, X_mk, Y_mn, M, N, K, stream, alpha);
    }

    void release() noexcept {
        for (auto& kv : cache_) {
            const auto& cp = kv.second;
            if (cp.ad && fn_ml_destroy_) fn_ml_destroy_(cp.ad);
            if (cp.bd && fn_ml_destroy_) fn_ml_destroy_(cp.bd);
            if (cp.cd && fn_ml_destroy_) fn_ml_destroy_(cp.cd);
            if (cp.dd && fn_ml_destroy_) fn_ml_destroy_(cp.dd);
            if (cp.md && fn_md_destroy_) fn_md_destroy_(cp.md);
        }
        cache_.clear();
        if (pref_ && fn_pref_destroy_) { fn_pref_destroy_(pref_); pref_ = nullptr; }
        if (handle_ && fn_destroy_) { fn_destroy_(handle_); handle_ = nullptr; }
        strata::hip_uma::free_gpu_buffer(ws_);
        ws_bytes_ = 0;
        if (lib_) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(lib_));
#else
            dlclose(lib_);
#endif
            lib_ = nullptr;
        }
        strata::hip_uma::free_gpu_buffer(rb_w16_);
        strata::hip_uma::free_gpu_buffer(rb_x16_);
        strata::hip_uma::free_gpu_buffer(rb_y16_);
        if (rb_handle_ && rb_destroy_) {
            (void)rb_destroy_(rb_handle_);
            rb_handle_ = nullptr;
        }
        if (rb_lib_) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(rb_lib_));
#else
            dlclose(rb_lib_);
#endif
            rb_lib_ = nullptr;
        }
        rb_create_ = nullptr;
        rb_destroy_ = nullptr;
        rb_set_stream_ = nullptr;
        rb_gemm_ex_ = nullptr;
        rb_get_ver_ = nullptr;
        rb_set_atomics_mode_ = nullptr;
        rb_hhs_loaded_ = false;
        rb_hhs_path_.clear();
        use_rocblas_ = false;
        ready_ = false;
    }

private:
    struct PlanKey {
        int in_type, out_type, M, N, K;
        bool operator==(const PlanKey& o) const noexcept {
            return in_type == o.in_type && out_type == o.out_type && M == o.M && N == o.N && K == o.K;
        }
    };
    struct PlanKeyHash {
        size_t operator()(const PlanKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.in_type) * 1315423911u;
            h ^= static_cast<size_t>(k.out_type) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.M) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct CachedPlan {
        bool valid = false;
        void* md = nullptr;
        void* ad = nullptr;
        void* bd = nullptr;
        void* cd = nullptr;
        void* dd = nullptr;
        DynBlasLtAlgo algo{};
    };

    bool build_plan(const PlanKey& k, CachedPlan& out) noexcept {
        if (fn_md_create_(&out.md, kCompF32, kTypeF32) != 0) return false;
        const int32_t ta = kOpT, tb = kOpN;
        if (fn_md_set_(out.md, kAttrTransA, &ta, sizeof(ta)) != 0 ||
            fn_md_set_(out.md, kAttrTransB, &tb, sizeof(tb)) != 0) {
            return false;
        }
        // Column-major A = W^T [K, N] (transA=T -> [N, K]), B = X^T [K, M], C=D = Y^T [N, M]
        if (fn_ml_create_(&out.ad, k.in_type,  static_cast<uint64_t>(k.K), static_cast<uint64_t>(k.N), static_cast<int64_t>(k.K)) != 0 ||
            fn_ml_create_(&out.bd, k.in_type,  static_cast<uint64_t>(k.K), static_cast<uint64_t>(k.M), static_cast<int64_t>(k.K)) != 0 ||
            fn_ml_create_(&out.cd, k.out_type, static_cast<uint64_t>(k.N), static_cast<uint64_t>(k.M), static_cast<int64_t>(k.N)) != 0 ||
            fn_ml_create_(&out.dd, k.out_type, static_cast<uint64_t>(k.N), static_cast<uint64_t>(k.M), static_cast<int64_t>(k.N)) != 0) {
            return false;
        }
        DynBlasLtHeurResult res[4]{};
        int returned = 0;
        if (fn_get_heur_(handle_, out.md, out.ad, out.bd, out.cd, out.dd, pref_, 4, res, &returned) != 0 || returned <= 0) {
            return false;
        }
        for (int i = 0; i < returned; ++i) {
            if (res[i].state == 0 && res[i].workspaceSize <= ws_bytes_) {
                out.algo = res[i].algo;
                out.valid = true;
                return true;
            }
        }
        return false;
    }

    using FnCreate      = int32_t (*)(void**);
    using FnDestroy     = int32_t (*)(void*);
    using FnMdCreate    = int32_t (*)(void**, int, int);
    using FnMdDestroy   = int32_t (*)(void*);
    using FnMdSet       = int32_t (*)(void*, int, const void*, size_t);
    using FnMlCreate    = int32_t (*)(void**, int, uint64_t, uint64_t, int64_t);
    using FnMlDestroy   = int32_t (*)(void*);
    using FnPrefCreate  = int32_t (*)(void**);
    using FnPrefDestroy = int32_t (*)(void*);
    using FnPrefSet     = int32_t (*)(void*, int, const void*, size_t);
    using FnGetHeur     = int32_t (*)(void*, void*, void*, void*, void*, void*, void*, int, DynBlasLtHeurResult*, int*);
    using FnMatmul      = int32_t (*)(void*, void*, const void*, const void*, void*, const void*, void*,
                                      const void*, const void*, void*, void*, void*, const DynBlasLtAlgo*,
                                      void*, size_t, hipStream_t);

    void* lib_ = nullptr;
    void* handle_ = nullptr;
    void* pref_ = nullptr;
    strata::hip_uma::GpuBuffer ws_{};
    size_t ws_bytes_ = 0;
    static constexpr int kRbOpN     = 111;
    static constexpr int kRbOpT     = 112;
    static constexpr int kRbTypeF16 = 150;
    static constexpr int kRbTypeF32 = 151;
    static constexpr int kRbAlgoStd = 0;
    static constexpr int kRbAlgoSol = 1;

    using FnRbCreate    = int32_t (*)(void**);
    using FnRbDestroy   = int32_t (*)(void*);
    using FnRbSetStream = int32_t (*)(void*, hipStream_t);
    using FnRbGetVer         = int32_t (*)(char*, size_t);
    using FnRbSetAtomicsMode = int32_t (*)(void*, int32_t);
    using FnRbGemmEx    = int32_t (*)(void*, int, int, int, int, int, const void*,
                                      const void*, int, int, const void*, int, int,
                                      const void*, const void*, int, int, void*, int, int,
                                      int, int, int32_t, uint32_t);

    void load_inkling_hhs_table() noexcept {
        rb_hhs_loaded_ = false;
        rb_hhs_path_.clear();
        if (!rb_get_ver_) return;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return;
        const std::string arch = strata::gemm::rocblas_v2::strip_gcn_arch_features(prop.gcnArchName);
        char ver_buf[128] = {};
        if (rb_get_ver_(ver_buf, sizeof(ver_buf)) != 0 || !ver_buf[0]) return;
        const std::string ver = ver_buf;
        const std::string os_tag = strata::core::rocblas_fp::current_os_tag();
        const std::string lib_hash = strata::core::rocblas_fp::rocblas_lib_sha256_16(
            reinterpret_cast<const void*>(rb_get_ver_));
        const int mp = prop.multiProcessorCount;
        const std::string fname = arch + "-rocblas-" + ver + "-inkling.txt";

        namespace fs = std::filesystem;
        fs::path exe_dir;
#ifdef _WIN32
        char exe_buf[4096] = {};
        const DWORD n = GetModuleFileNameA(nullptr, exe_buf, sizeof(exe_buf));
        if (n > 0 && n < sizeof(exe_buf)) exe_dir = fs::path(std::string(exe_buf, n)).parent_path();
#else
        char exe_buf[4096] = {};
        const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (n > 0) exe_dir = fs::path(std::string(exe_buf, static_cast<size_t>(n))).parent_path();
#endif
        const char* ink_rb_env = std::getenv("STRATA_INK_ROCBLAS");
        const auto candidates = collect_inkling_hhs_candidates(
            arch, ver, os_tag, exe_dir,
            ink_rb_env,
            std::getenv("STRATA_INK_ROCBLAS_TUNING"),
            INKLING2MINI_GETENV("STRATA_GEMM_ROCBLAS_TUNING", "STRATA_ROCBLAS_TUNING"));

        std::string last_err = "no candidate table found for " + fname;
        bool unused_toggle = true;
        if (ink_rb_env && *ink_rb_env && !parse_rocblas_toggle(ink_rb_env, unused_toggle)) {
            std::error_code ec;
            if (!fs::exists(fs::path(ink_rb_env), ec)) {
                last_err = "STRATA_INK_ROCBLAS override path not found: " + std::string(ink_rb_env);
            }
        }
        for (const auto& c : candidates) {
            std::error_code ec;
            if (!fs::is_regular_file(c, ec)) continue;
            std::string err;
            if (rb_hhs_table_.load(c.string(), arch, ver, os_tag, lib_hash, /*allow_v1_windows=*/false, err)) {
                rb_hhs_loaded_ = true;
                rb_hhs_path_ = c.string();
                std::fprintf(stderr,
                             "[ink-hip] rocBLAS HHS table loaded (%zu rows, %s, %s, os=%s, lib=%s) from %s\n",
                             rb_hhs_table_.rows().size(), arch.c_str(), ver.c_str(), os_tag.c_str(),
                             lib_hash.c_str(), c.c_str());
                if (rb_hhs_table_.mp() > 0 && mp > 0 && rb_hhs_table_.mp() != mp) {
                    std::fprintf(stderr,
                                 "[ink-hip] [WARN] rocBLAS HHS table tuned on mp=%d, running on mp=%d\n",
                                 rb_hhs_table_.mp(), mp);
                }
                return;
            }
            last_err = err + " (" + c.string() + ")";
        }
        std::fprintf(stderr, "[ink-hip] rocBLAS HHS table unavailable (%s); using default rocBLAS\n",
                     last_err.c_str());
    }

    bool ensure_buf(strata::hip_uma::GpuBuffer& buf, size_t need_bytes) noexcept {
        if (buf.dev_ptr != nullptr && buf.bytes >= need_bytes) return true;
        strata::hip_uma::free_gpu_buffer(buf);
        return strata::hip_uma::alloc_gpu_buffer(buf, need_bytes, is_uma_) == hipSuccess;
    }

    void* rb_lib_ = nullptr;
    void* rb_handle_ = nullptr;
    FnRbCreate rb_create_ = nullptr;
    FnRbDestroy rb_destroy_ = nullptr;
    FnRbSetStream rb_set_stream_ = nullptr;
    FnRbGemmEx rb_gemm_ex_ = nullptr;
    FnRbGetVer rb_get_ver_ = nullptr;
    FnRbSetAtomicsMode rb_set_atomics_mode_ = nullptr;
    strata::prefill::rocblas_tuning::Table rb_hhs_table_{};
    bool rb_hhs_loaded_ = false;
    std::string rb_hhs_path_;
    strata::hip_uma::GpuBuffer rb_w16_{};
    strata::hip_uma::GpuBuffer rb_x16_{};
    strata::hip_uma::GpuBuffer rb_y16_{};
    bool use_rocblas_ = false;
    bool is_uma_ = false;
    bool ready_ = false;
    std::unordered_map<PlanKey, CachedPlan, PlanKeyHash> cache_;

    FnCreate      fn_create_       = nullptr;
    FnDestroy     fn_destroy_      = nullptr;
    FnMdCreate    fn_md_create_    = nullptr;
    FnMdDestroy   fn_md_destroy_   = nullptr;
    FnMdSet       fn_md_set_       = nullptr;
    FnMlCreate    fn_ml_create_    = nullptr;
    FnMlDestroy   fn_ml_destroy_   = nullptr;
    FnPrefCreate  fn_pref_create_  = nullptr;
    FnPrefDestroy fn_pref_destroy_ = nullptr;
    FnPrefSet     fn_pref_set_     = nullptr;
    FnGetHeur     fn_get_heur_     = nullptr;
    FnMatmul      fn_matmul_       = nullptr;
};

}  // namespace strata::inkling2::hip
