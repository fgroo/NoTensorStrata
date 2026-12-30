// primitives/gemm/rdna2_w8_sdot4/w8_sdot4_launch.hpp
// Header-only discrete RDNA2 (gfx1030/1031/1032) planar INT8 sdot4 GEMM runtime launcher.
//
// Zero -fgpu-rdc, zero getenv calls, zero raw heap allocations, zero bundled HSACO payloads.
// Callers supply the 8 padded W8 HSACO images, parse their own env flags into requested/fallback
// tile modes via parse_tile_mode(const char*), and pass a small POD LaunchConfig for policy knobs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#define STRATA_RDNA2_W8_SDOT4_HAS_HIP 1
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <mutex>
#endif

namespace strata::primitives::rdna2_w8_sdot4 {

inline constexpr int kMaxDevices = 16;
inline constexpr int kNumKBlocks = 4;  // slots: 0->32, 1->64, 2->128, 3->256
inline constexpr unsigned kTileN = 128u;
inline constexpr unsigned kTileT128 = 128u;
inline constexpr unsigned kTileT64 = 64u;
inline constexpr unsigned kThreads128 = 256u;
inline constexpr unsigned kThreads64 = 128u;

/// Pure POD launch/load policy (env-free; callers parse their own env variables).
struct LaunchConfig {
    int64_t auto_64t_t_lt = 512;          // auto-pick 128x64_128t when T < auto_64t_t_lt
    int64_t auto_64t_n_lt = 4096;         // or when N < auto_64t_n_lt
    bool allow_64t = true;                // load and allow optional 128x64_128t kernels
    bool require_ptr_align8 = true;       // reject W_i8/X_i8 pointers not 8-byte aligned
    bool require_align16_for_64t = true;  // require W_i8/X_i8/ldk 16-byte aligned for 128x64_128t
    bool clear_error_on_fail = true;      // clear sticky HIP error on module load failure
    const char* diag_tag = "rdna2_w8_sdot4";
};

/// Caller-supplied pointers to the 4 primary (128x128_pad) and 4 optional (128x64_128t_pad) HSACOs.
/// Slot mapping: 0->kblock 32, 1->64, 2->128, 3->256.
struct KernelImages {
    const uint8_t* imgs128[kNumKBlocks] = {};
    const uint8_t* imgs64t[kNumKBlocks] = {};
    const char* syms128[kNumKBlocks] = {
        "w8_sdot4_q8_32_128x128_pad_f32",
        "w8_sdot4_q8_64_128x128_pad_f32",
        "w8_sdot4_q8_128_128x128_pad_f32",
        "w8_sdot4_q8_256_128x128_pad_f32",
    };
    const char* syms64t[kNumKBlocks] = {
        "w8_sdot4_q8_32_128x64_128t_pad_f32",
        "w8_sdot4_q8_64_128x64_128t_pad_f32",
        "w8_sdot4_q8_128_128x64_128t_pad_f32",
        "w8_sdot4_q8_256_128x64_128t_pad_f32",
    };
    // Optional image sets for architectures whose payloads differ from the base gfx1030 set.
    const KernelImages* images_gfx1031 = nullptr;
    const KernelImages* images_gfx1032 = nullptr;
};

struct ResolvedDims {
    int64_t k = 0;
    int64_t n = 0;
    int64_t t = 0;
    int64_t ldy = 0;
    int64_t ldk = 0;
    int slot = -1;
};

struct TileChoice {
    bool use_64t = false;
    unsigned block_n = kTileN;
    unsigned block_t = kTileT128;
    unsigned threads = kThreads128;
    unsigned grid_x = 0u;
    unsigned grid_y = 0u;
};

struct __attribute__((packed)) KernelArgs {
    const void* w_i8;
    const void* w_d;
    const void* x_i8;
    const void* x_d;
    void* y_f32;
    int32_t k;
    int32_t n;
    int32_t t;
    int32_t ldy;
    int32_t ldk;
};

static_assert(sizeof(KernelArgs) == 60, "W8 sdot4 packed kernarg size must be 60 bytes");
static_assert(std::is_standard_layout_v<KernelArgs>, "KernelArgs must be standard layout");
static_assert(std::is_trivially_copyable_v<KernelArgs>, "KernelArgs must be trivially copyable");

/// Recommended padded byte row stride for planar W8 matrices (breaks power-of-2 L2/HBM aliasing).
inline constexpr int64_t padded_ldk(int64_t k) noexcept {
    return ((k & 511) == 0) ? (k + 64) : k;
}

inline constexpr bool valid_kb(int kb) noexcept {
    return kb == 32 || kb == 64 || kb == 128 || kb == 256;
}

inline constexpr int kb_slot(int kb) noexcept {
    switch (kb) {
        case 32:  return 0;
        case 64:  return 1;
        case 128: return 2;
        case 256: return 3;
        default:  return -1;
    }
}

/// Pure exact architecture-name match (NUL or a feature suffix after the name).
inline bool arch_name_is(const char* gcn, const char* name) noexcept {
    if (gcn == nullptr || name == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

/// Pure architecture-name match for discrete RDNA2 (exact name followed by NUL or ':').
inline bool is_discrete_rdna2_arch(const char* gcn) noexcept {
    return arch_name_is(gcn, "gfx1030") || arch_name_is(gcn, "gfx1031") || arch_name_is(gcn, "gfx1032");
}

// Select the payload set for a device.  The base set is gfx1030; other
// architectures need their own set.  RDNA1 and unknown cards return nullptr,
// which tells callers to use their ordinary GEMM fallback instead of loading
// an incompatible HSACO.
inline const KernelImages* kernel_images_for_arch(const KernelImages& imgs, const char* gcn) noexcept {
    if (arch_name_is(gcn, "gfx1030")) return &imgs;
    if (arch_name_is(gcn, "gfx1031")) return imgs.images_gfx1031;
    if (arch_name_is(gcn, "gfx1032")) return imgs.images_gfx1032;
    return nullptr;
}

/// Pure tile-mode parser: "0"/"128x128" -> 0, "1"/"128x64" -> 1, null/empty/other -> -1 (auto).
inline int parse_tile_mode(const char* env_val) noexcept {
    if (!env_val || !env_val[0]) return -1;
    if (std::strcmp(env_val, "0") == 0 || std::strcmp(env_val, "128x128") == 0) return 0;
    if (std::strcmp(env_val, "1") == 0 || std::strcmp(env_val, "128x64") == 0) return 1;
    return -1;
}

inline bool is_aligned8_ptrs(const void* w_i8, const void* x_i8) noexcept {
    return (((reinterpret_cast<uintptr_t>(w_i8) | reinterpret_cast<uintptr_t>(x_i8)) & 7u) == 0u);
}

inline bool is_aligned16(const void* w_i8, const void* x_i8, int64_t ldk) noexcept {
    return ((ldk & 15) == 0) &&
           (((reinterpret_cast<uintptr_t>(w_i8) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u);
}

/// Validate launch dimensions/alignment and resolve default ldk/ldy values.
inline bool validate_and_resolve_dims(const void* w_i8, const void* x_i8,
                                      int64_t k, int64_t n, int64_t t,
                                      int64_t ldy, int64_t ldk, int kblock,
                                      const LaunchConfig& cfg,
                                      ResolvedDims& out) noexcept {
    const int slot = kb_slot(kblock);
    if (slot < 0 || k <= 0 || n <= 0 || t <= 0 || (k % kblock) != 0) return false;
    const int64_t eff_ldk = (ldk <= 0) ? k : ldk;
    if (eff_ldk < k || (eff_ldk & 7) != 0) return false;
    if (cfg.require_ptr_align8 && !is_aligned8_ptrs(w_i8, x_i8)) return false;
    const int64_t eff_ldy = (ldy <= 0) ? n : ldy;
    constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
    if (k > kI32Max || n > kI32Max || t > kI32Max || eff_ldy > kI32Max || eff_ldk > kI32Max) {
        return false;
    }
    out.k = k;
    out.n = n;
    out.t = t;
    out.ldy = eff_ldy;
    out.ldk = eff_ldk;
    out.slot = slot;
    return true;
}

/// Select tile shape and launch geometry for a validated GEMM shape.
inline TileChoice select_tile(int64_t n, int64_t t,
                              bool has_64t, bool aligned16,
                              int requested_mode, int fallback_mode,
                              const LaunchConfig& cfg = {}) noexcept {
    const int eff_mode = (requested_mode >= 0) ? requested_mode : fallback_mode;
    const bool can_64t = cfg.allow_64t && has_64t && (!cfg.require_align16_for_64t || aligned16);
    const bool use_64t =
        can_64t && (eff_mode == 1 || (eff_mode < 0 && (t < cfg.auto_64t_t_lt || n < cfg.auto_64t_n_lt)));
    TileChoice tc{};
    tc.use_64t = use_64t;
    tc.block_n = kTileN;
    tc.block_t = use_64t ? kTileT64 : kTileT128;
    tc.threads = use_64t ? kThreads64 : kThreads128;
    tc.grid_x = (n > 0)
                    ? static_cast<unsigned>((n + static_cast<int64_t>(tc.block_n) - 1) /
                                            static_cast<int64_t>(tc.block_n))
                    : 0u;
    tc.grid_y = (t > 0)
                    ? static_cast<unsigned>((t + static_cast<int64_t>(tc.block_t) - 1) /
                                            static_cast<int64_t>(tc.block_t))
                    : 0u;
    return tc;
}

#if defined(STRATA_RDNA2_W8_SDOT4_HAS_HIP)

inline bool is_discrete_rdna2_device(int dev) noexcept {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    return is_discrete_rdna2_arch(prop.gcnArchName);
}

struct DeviceMods {
    std::atomic<int> state{0};  // 0 = uninitialized, 1 = loaded ok, 2 = failed / unsupported
    hipModule_t mod128[kNumKBlocks] = {};
    hipFunction_t fn128[kNumKBlocks] = {};
    hipModule_t mod64t[kNumKBlocks] = {};
    hipFunction_t fn64t[kNumKBlocks] = {};
};

/// Thread-safe per-device hipModuleLoadData cache for the 8 padded W8 sdot4 HSACOs.
struct ModuleCache {
    std::mutex mu;
    DeviceMods devices[kMaxDevices];

    DeviceMods* get_device_mods(const KernelImages& imgs, const LaunchConfig& cfg = {}) noexcept {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return nullptr;
        DeviceMods& dm = devices[dev];
        const int cur = dm.state.load(std::memory_order_acquire);
        if (cur != 0) return (cur == 1) ? &dm : nullptr;

        std::lock_guard<std::mutex> lock(mu);
        const int recheck = dm.state.load(std::memory_order_relaxed);
        if (recheck != 0) return (recheck == 1) ? &dm : nullptr;

        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            if (cfg.clear_error_on_fail) (void)hipGetLastError();
            dm.state.store(2, std::memory_order_release);
            return nullptr;
        }
        const KernelImages* selected = kernel_images_for_arch(imgs, prop.gcnArchName);
        if (!selected) {
            dm.state.store(2, std::memory_order_release);
            return nullptr;
        }

        bool ok_all = true;
        for (int i = 0; i < kNumKBlocks; ++i) {
            if (!selected->imgs128[i] || !selected->syms128[i] ||
                hipModuleLoadData(&dm.mod128[i], selected->imgs128[i]) != hipSuccess ||
                hipModuleGetFunction(&dm.fn128[i], dm.mod128[i], selected->syms128[i]) != hipSuccess) {
                dm.fn128[i] = nullptr;
                ok_all = false;
            }
        }
        if (!ok_all) {
            const char* tag = cfg.diag_tag ? cfg.diag_tag : "rdna2_w8_sdot4";
            std::fprintf(stderr, "%s: failed to load embedded padded W8 sdot4 HSACOs for %s on dev %d\n",
                         tag, prop.gcnArchName[0] ? prop.gcnArchName : "unknown", dev);
            for (int i = 0; i < kNumKBlocks; ++i) {
                if (dm.mod128[i]) (void)hipModuleUnload(dm.mod128[i]);
                dm.mod128[i] = nullptr;
                dm.fn128[i] = nullptr;
            }
            if (cfg.clear_error_on_fail) (void)hipGetLastError();
            dm.state.store(2, std::memory_order_release);
            return nullptr;
        }

        if (cfg.allow_64t) {
            for (int i = 0; i < kNumKBlocks; ++i) {
                if (!selected->imgs64t[i] || !selected->syms64t[i] ||
                    hipModuleLoadData(&dm.mod64t[i], selected->imgs64t[i]) != hipSuccess ||
                    hipModuleGetFunction(&dm.fn64t[i], dm.mod64t[i], selected->syms64t[i]) != hipSuccess) {
                    if (dm.mod64t[i]) (void)hipModuleUnload(dm.mod64t[i]);
                    dm.mod64t[i] = nullptr;
                    dm.fn64t[i] = nullptr;
                    (void)hipGetLastError();
                }
            }
        }

        dm.state.store(1, std::memory_order_release);
        return &dm;
    }

    hipFunction_t get_primary_fn(const KernelImages& imgs, int kblock,
                                 const LaunchConfig& cfg = {}) noexcept {
        const int slot = kb_slot(kblock);
        if (slot < 0) return nullptr;
        DeviceMods* dm = get_device_mods(imgs, cfg);
        return dm ? dm->fn128[slot] : nullptr;
    }

    bool launch(const KernelImages& imgs,
                const int8_t* w_i8, const float* w_d,
                const int8_t* x_i8, const float* x_d,
                float* y_f32,
                int64_t k, int64_t n, int64_t t,
                int64_t ldy, int64_t ldk, int kblock,
                hipStream_t stream,
                int requested_tile_mode, int fallback_tile_mode,
                const LaunchConfig& cfg = {}) noexcept {
        ResolvedDims dims{};
        if (!validate_and_resolve_dims(w_i8, x_i8, k, n, t, ldy, ldk, kblock, cfg, dims)) {
            return false;
        }
        DeviceMods* dm = get_device_mods(imgs, cfg);
        if (!dm) return false;
        const bool aligned16 = is_aligned16(w_i8, x_i8, dims.ldk);
        const TileChoice tc = select_tile(
            dims.n, dims.t, dm->fn64t[dims.slot] != nullptr, aligned16,
            requested_tile_mode, fallback_tile_mode, cfg);
        hipFunction_t fn = tc.use_64t ? dm->fn64t[dims.slot] : dm->fn128[dims.slot];
        if (!fn) return false;
        KernelArgs args{
            w_i8, w_d, x_i8, x_d, y_f32,
            static_cast<int32_t>(dims.k),
            static_cast<int32_t>(dims.n),
            static_cast<int32_t>(dims.t),
            static_cast<int32_t>(dims.ldy),
            static_cast<int32_t>(dims.ldk),
        };
        size_t arg_sz = sizeof(args);
        void* param_cfg[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
            HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
            HIP_LAUNCH_PARAM_END
        };
        return hipModuleLaunchKernel(
                   fn, tc.grid_x, tc.grid_y, 1u,
                   tc.threads, 1u, 1u,
                   0u, stream, nullptr, param_cfg) == hipSuccess;
    }
};

/// Process-wide cache shared across callers to avoid loading the 8 HSACOs twice per device.
inline ModuleCache& shared_module_cache() noexcept {
    static ModuleCache cache;
    return cache;
}

#endif  // STRATA_RDNA2_W8_SDOT4_HAS_HIP

}  // namespace strata::primitives::rdna2_w8_sdot4
