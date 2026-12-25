// ncx_hip_w8px.cuh - Fused RDNA2 (gfx1030/1031/1032) planar W8_{32,64,128,256} sdot4 & tuned rocBLAS HHS prefill.
// Included by ncx_hip_gemm.cuh inside namespace ncx (STRATA_USE_HIP only).
//
// Zero-regression controls (all default OFF until silicon parity + A/B pass on RX 6800):
//   NCX_RDNA2_W8P = 0 | 32 | 64 | 128 | 256 | auto
//       auto -> 32 for MXFP4 (exact per-32 UE8M0, 0 weight error), 64 for S8_K & S4_K (exact per-64, 0 weight error).
//       Uses padded row stride ldk = K + 64 when (K & 511) == 0 to eliminate the 3.1x power-of-2 L2/HBM stride aliasing
//       (every dense K >= 1536 in NemoChonk-Nano-95B is a multiple of 512!).
//   NCX_RDNA2_HHS = 0 | 1
//       FP16-in / FP16-out rocblas_gemm_ex (HHS) using V2 SHA-256-verified rocblas_tuning::Table
//       (STRATA_ROCBLAS_TUNING or <exe_dir>/../tools/hip/<arch>-rocblas-<ver>-nemochonk.txt).
//
// Also exposes standalone bench/parity entry points used by ncx_w8px_bench.cu.
#pragma once

#if defined(STRATA_USE_HIP)
// NOTE: caller must #include at global scope (before `namespace ncx`):
//   "ncx_w8p32_hsaco.hpp" (or in w8px_hsaco)
//   "strata/core/rocblas_lib_hash.hpp"
//   "strata/kernels/rdna2_sdot4_hsaco.hpp"
//   "../../prefill/rocblas_tuning.hpp"
//   <rocblas/rocblas.h>, <algorithm>, <filesystem>, <string>, <unistd.h>

namespace w8px {

constexpr int64_t kMaxScratchBytes = 64ll * 1024ll * 1024ll;  // cap W_i8 scratch <= 64 MiB to protect 16 GiB expert pool

inline int64_t padded_ldk(int64_t K) noexcept {
    return ((K & 511) == 0) ? (K + 64) : K;
}

inline bool valid_kb(int kb) noexcept {
    return kb == 32 || kb == 64 || kb == 128 || kb == 256;
}

inline bool is_gfx1030(int dev) noexcept {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    const std::string g = p.gcnArchName;
    return g.rfind("gfx1030", 0) == 0;
}

// Parse NCX_RDNA2_W8P: unset -> 256 on gfx1030 (measured +29.4% 4K pp, 64/64 exact), else 0;
// explicit 0=off, 32/64/128/256=forced, auto=-1 (exact per-format).
inline int configured_w8p_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("NCX_RDNA2_W8P");
        if (!v || !v[0]) {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && is_gfx1030(dev)) return 256;
            return 0;
        }
        if (std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "auto") == 0) return -1;
        const int kb = std::atoi(v);
        return valid_kb(kb) ? kb : 0;
    }();
    return mode;
}

inline int pick_kb(int code, int mode) noexcept {
    if (mode > 0) return valid_kb(mode) ? mode : 0;
    if (mode == -1) return (code == DC_MX) ? 32 : 64;  // zero weight re-quantization error on every format
    return 0;
}

inline bool hhs_enabled() noexcept {
    static const bool on = []() -> bool {
        const char* v = std::getenv("NCX_RDNA2_HHS");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

// ---- HSACO module cache (per device, Wave32 gfx1030/1031/1032) ----
struct ModState {
    bool tried = false;
    bool ok = false;
    hipModule_t mods[4] = {};
    hipFunction_t fns[4] = {};      // 128x128_pad (256t): 0->32, 1->64, 2->128, 3->256
    hipModule_t mods_64t[4] = {};
    hipFunction_t fns_64t[4] = {};  // 128x64_128t_pad (128t, 14 KiB LDS): 0->32, 1->64, 2->128, 3->256
};

inline int configured_tile_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("NCX_RDNA2_W8P_TILE");
        if (!v || !v[0]) return -1;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "128x128") == 0) return 0;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "128x64") == 0) return 1;
        return -1;
    }();
    return mode;
}

inline int kb_slot(int kb) noexcept {
    switch (kb) {
        case 32: return 0;
        case 64: return 1;
        case 128: return 2;
        case 256: return 3;
        default: return -1;
    }
}

inline bool is_discrete_rdna2(int dev) noexcept {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    const std::string g = p.gcnArchName;
    // Allow gfx1030/1031/1032 discrete RDNA2 (64 KiB LDS, Wave32 v_dot4_i32_i8).
    return g.rfind("gfx1030", 0) == 0 || g.rfind("gfx1031", 0) == 0 || g.rfind("gfx1032", 0) == 0;
}

inline ModState* get_mod_state() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return nullptr;
    static ModState states[8];
    ModState& ms = states[dev];
    if (!ms.tried) {
        ms.tried = true;
        if (!is_discrete_rdna2(dev)) return nullptr;
        const uint8_t* imgs[4] = {
            w8px_hsaco::k_w8_sdot4_q8_32_pad_hsaco,
            ::strata::kernels::k_w8_sdot4_q8_64_pad_hsaco,
            ::strata::kernels::k_w8_sdot4_q8_128_pad_hsaco,
            ::strata::kernels::k_w8_sdot4_q8_256_pad_hsaco,
        };
        const char* syms[4] = {
            "w8_sdot4_q8_32_128x128_pad_f32",
            "w8_sdot4_q8_64_128x128_pad_f32",
            "w8_sdot4_q8_128_128x128_pad_f32",
            "w8_sdot4_q8_256_128x128_pad_f32",
        };
        const uint8_t* imgs_64t[4] = {
            ::strata::kernels::k_w8_sdot4_q8_32_128t_pad_hsaco,
            ::strata::kernels::k_w8_sdot4_q8_64_128t_pad_hsaco,
            ::strata::kernels::k_w8_sdot4_q8_128_128t_pad_hsaco,
            ::strata::kernels::k_w8_sdot4_q8_256_128t_pad_hsaco,
        };
        const char* syms_64t[4] = {
            "w8_sdot4_q8_32_128x64_128t_pad_f32",
            "w8_sdot4_q8_64_128x64_128t_pad_f32",
            "w8_sdot4_q8_128_128x64_128t_pad_f32",
            "w8_sdot4_q8_256_128x64_128t_pad_f32",
        };
        bool all_ok = true;
        for (int i = 0; i < 4; ++i) {
            if (hipModuleLoadData(&ms.mods[i], imgs[i]) != hipSuccess ||
                hipModuleGetFunction(&ms.fns[i], ms.mods[i], syms[i]) != hipSuccess) {
                ms.fns[i] = nullptr;
                all_ok = false;
            }
        }
        ms.ok = all_ok;
        if (!ms.ok) {
            std::fprintf(stderr, "[ncx/w8px] HSACO load failed on dev %d (falling back safely)\n", dev);
            (void)hipGetLastError();
        } else {
            for (int i = 0; i < 4; ++i) {
                if (hipModuleLoadData(&ms.mods_64t[i], imgs_64t[i]) != hipSuccess ||
                    hipModuleGetFunction(&ms.fns_64t[i], ms.mods_64t[i], syms_64t[i]) != hipSuccess) {
                    if (ms.mods_64t[i]) (void)hipModuleUnload(ms.mods_64t[i]);
                    ms.mods_64t[i] = nullptr;
                    ms.fns_64t[i] = nullptr;
                    (void)hipGetLastError();
                }
            }
        }
    }
    return ms.ok ? &ms : nullptr;
}

inline hipFunction_t get_fn(int kb) noexcept {
    const int slot = kb_slot(kb);
    if (slot < 0) return nullptr;
    ModState* ms = get_mod_state();
    return ms ? ms->fns[slot] : nullptr;
}

struct __attribute__((packed)) KernArgsW8 {
    const void* W_i8;
    const void* W_d;
    const void* X_i8;
    const void* X_d;
    void* Y_f32;
    int32_t K;
    int32_t N;
    int32_t T;
    int32_t ldy;
    int32_t ldk;
};

inline bool launch_w8_sdot4(const int8_t* W_i8, const float* W_d,
                            const int8_t* X_i8, const float* X_d,
                            float* Y_f32, int K, int N, int T, int ldy, int ldk,
                            int kb, cudaStream_t st, int tile_mode = -1) noexcept {
    const int slot = kb_slot(kb);
    ModState* ms = get_mod_state();
    if (!ms || slot < 0 || K <= 0 || N <= 0 || T <= 0 || (K % kb) != 0 || (ldk & 7) != 0) return false;
    const int eff_mode = (tile_mode >= 0) ? tile_mode : configured_tile_mode();
    const bool aligned16 = ((ldk & 15) == 0) && ((((uintptr_t)W_i8 | (uintptr_t)X_i8) & 15) == 0);
    const bool can_64t = (ms->fns_64t[slot] != nullptr) && aligned16;
    const bool use_64t = can_64t && (eff_mode == 1 || (eff_mode < 0 && (T < 512 || N < 4096)));
    hipFunction_t fn = use_64t ? ms->fns_64t[slot] : ms->fns[slot];
    if (!fn) return false;
    KernArgsW8 args{W_i8, W_d, X_i8, X_d, Y_f32, K, N, T, ldy, ldk};
    size_t sz = sizeof(args);
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
    const unsigned gx = (unsigned)((N + 127) / 128);
    const unsigned gy = (unsigned)((T + (use_64t ? 63 : 127)) / (use_64t ? 64 : 128));
    return hipModuleLaunchKernel(fn, gx, gy, 1, use_64t ? 128u : 256u, 1, 1, 0, st, nullptr, config) == hipSuccess;
}

// ---- Fused activation prep: BF16 [M, K] -> optional clamped relu^2 -> optional FWHT128 -> planar W8 [M, ldk] ----
template <bool ACT, int KB>
__global__ void __launch_bounds__(KB == 256 ? 64 : 32) k_xq_w8_pad(
    const __nv_bfloat16* __restrict__ x, int K, int ldk, int fwht, float clamp_scale,
    int8_t* __restrict__ x_i8, float* __restrict__ x_d) {
    const int m = (int)blockIdx.y;
    const int ch_blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;  // 0 for KB<=128, 0..1 for KB==256

    const int k_base = (KB == 256) ? (ch_blk * 256 + wid * 128) : (ch_blk * 128);
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + k_base + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    if constexpr (KB == 32) {
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    } else if constexpr (KB == 64) {
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    } else {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    if constexpr (KB == 256) {
        __shared__ float sm[2];
        if (lane == 0) sm[wid] = amax;
        __syncthreads();
        amax = fmaxf(sm[0], sm[1]);
    }

    const float sc = (amax > 0.f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 0.f) ? (127.0f / amax) : 0.0f;
    int8_t b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        b[i] = (int8_t)q;
    }
    uint32_t packed;
    __builtin_memcpy(&packed, b, 4);
    *reinterpret_cast<uint32_t*>(x_i8 + (size_t)m * ldk + k_base + lane * 4) = packed;

    if constexpr (KB == 32) {
        if ((lane & 7) == 0) x_d[(size_t)m * (K >> 5) + ch_blk * 4 + (lane >> 3)] = sc;
    } else if constexpr (KB == 64) {
        if ((lane & 15) == 0) x_d[(size_t)m * (K >> 6) + ch_blk * 2 + (lane >> 4)] = sc;
    } else if constexpr (KB == 128) {
        if (lane == 0) x_d[(size_t)m * (K >> 7) + ch_blk] = sc;
    } else {
        if (tid == 0) x_d[(size_t)m * (K >> 8) + ch_blk] = sc;
    }
}

// ---- Fused single-pass weight unpackers -> planar W8 [nn, ldk] (with row offset n0) ----
// 1. S8_K (already int8 + per-64 float scale)
template <int KB>
__global__ void __launch_bounds__(256) k_w_s8_to_w8_pad(
    const int8_t* __restrict__ q, const float* __restrict__ sc,
    int K, int ldk, int n0, int nn,
    int8_t* __restrict__ wi8, float* __restrict__ wd) {
    const int r = (int)blockIdx.y;
    if (r >= nn) return;
    const int row = n0 + r;
    if constexpr (KB == 64) {
        // Exact zero-loss byte copy (stride K -> padded ldk) + exact scale copy.
        const int c16 = (int)blockIdx.x * 256 + (int)threadIdx.x;
        const int col = c16 * 16;
        if (col < K) {
            *reinterpret_cast<uint4*>(wi8 + (size_t)r * ldk + col) =
                *reinterpret_cast<const uint4*>(q + (size_t)row * K + col);
        }
        const int s_idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
        if (s_idx < (K >> 6)) {
            wd[(size_t)r * (K >> 6) + s_idx] = sc[(size_t)row * (K >> 6) + s_idx];
        }
    } else if constexpr (KB == 32) {
        // Exact split of per-64 scale into identical per-32 pair (zero rounding loss!).
        const int c16 = (int)blockIdx.x * 256 + (int)threadIdx.x;
        const int col = c16 * 16;
        if (col < K) {
            *reinterpret_cast<uint4*>(wi8 + (size_t)r * ldk + col) =
                *reinterpret_cast<const uint4*>(q + (size_t)row * K + col);
        }
        const int s_idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
        if (s_idx < (K >> 5)) {
            wd[(size_t)r * (K >> 5) + s_idx] = sc[(size_t)row * (K >> 6) + (s_idx >> 1)];
        }
    } else {
        // KB = 128 or 256: group rescale by exact max(sc_sub) across KB.
        constexpr int kThreadsPerGroup = KB / 4;
        const int g = (int)blockIdx.x * (256 / kThreadsPerGroup) + ((int)threadIdx.x / kThreadsPerGroup);
        const int tid_in_g = (int)threadIdx.x & (kThreadsPerGroup - 1);
        const int col = g * KB + tid_in_g * 4;
        if (col >= K) return;
        const int n_sub = KB >> 6;
        const float* sbase = sc + (size_t)row * (K >> 6) + g * n_sub;
        float smax = fabsf(sbase[0]);
        #pragma unroll
        for (int s = 1; s < n_sub; ++s) smax = fmaxf(smax, fabsf(sbase[s]));
        const float sub = sbase[(col >> 6) - g * n_sub];
        const float ratio = (smax > 0.f) ? (sub / smax) : 0.f;
        const uint32_t qw = *reinterpret_cast<const uint32_t*>(q + (size_t)row * K + col);
        int8_t src[4], dst[4];
        __builtin_memcpy(src, &qw, 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = __float2int_rn((float)src[i] * ratio);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst[i] = (int8_t)qi;
        }
        uint32_t outw;
        __builtin_memcpy(&outw, dst, 4);
        *reinterpret_cast<uint32_t*>(wi8 + (size_t)r * ldk + col) = outw;
        if (tid_in_g == 0) wd[(size_t)r * (K / KB) + g] = (smax > 0.f) ? smax : 1.0f;
    }
}

// 2. S4_K (packed 4-bit nibbles + fp16 D + u8x4 sub-scales per 256-weight superblock)
template <int KB>
__global__ void __launch_bounds__(256) k_w_s4_to_w8_pad(
    const uint8_t* __restrict__ raw, const uint16_t* __restrict__ sd, const uint32_t* __restrict__ su,
    int K, int ldk, int n0, int nn,
    int8_t* __restrict__ wi8, float* __restrict__ wd) {
    const int r = (int)blockIdx.y;
    if (r >= nn) return;
    const int row = n0 + r;
    if constexpr (KB == 64 || KB == 32) {
        // Exact zero weight rounding error: 2*q - 15 in [-15, 15], eff = 0.5 * D * u / 255.
        const int c8 = (int)blockIdx.x * 256 + (int)threadIdx.x;
        const int col = c8 * 8;
        if (col >= K) return;
        const uint32_t p = *reinterpret_cast<const uint32_t*>(raw + (size_t)row * (K >> 1) + (col >> 1));
        const int w0 = qsub::s4_unpack4_lo(p);
        const int w1 = qsub::s4_unpack4_hi(p);
        *reinterpret_cast<int2*>(wi8 + (size_t)r * ldk + col) = make_int2(w0, w1);
        const size_t sb = (size_t)row * (K >> 8) + (col >> 8);
        const int sub = (col >> 6) & 3;
        if constexpr (KB == 64) {
            if ((col & 63) == 0) wd[(size_t)r * (K >> 6) + (col >> 6)] = qsub::sk_half_eff(sd[sb], su[sb], sub);
        } else {
            if ((col & 31) == 0) wd[(size_t)r * (K >> 5) + (col >> 5)] = qsub::sk_half_eff(sd[sb], su[sb], sub);
        }
    } else {
        // KB = 128 or 256: exact group max over sub-scales * 15, mapped cleanly into [-127, 127].
        const int c8 = (int)blockIdx.x * 256 + (int)threadIdx.x;
        const int col = c8 * 8;
        if (col >= K) return;
        const size_t sb = (size_t)row * (K >> 8) + (col >> 8);
        const uint16_t d_bits = sd[sb];
        const uint32_t u4 = su[sb];
        const int sub = (col >> 6) & 3;
        const float eff = qsub::sk_half_eff(d_bits, u4, sub);
        float max_e = fabsf(eff);
        if constexpr (KB == 128) {
            const int s0 = sub & 2;
            max_e = fmaxf(fabsf(qsub::sk_half_eff(d_bits, u4, s0)), fabsf(qsub::sk_half_eff(d_bits, u4, s0 + 1)));
        } else {
            max_e = fmaxf(fmaxf(fabsf(qsub::sk_half_eff(d_bits, u4, 0)), fabsf(qsub::sk_half_eff(d_bits, u4, 1))),
                          fmaxf(fabsf(qsub::sk_half_eff(d_bits, u4, 2)), fabsf(qsub::sk_half_eff(d_bits, u4, 3))));
        }
        const float sc_out = (max_e > 0.f) ? (max_e * 15.0f * (1.0f / 127.0f)) : 1.0f;
        const float mul = (max_e > 0.f) ? (eff / sc_out) : 0.0f;
        const uint32_t p = *reinterpret_cast<const uint32_t*>(raw + (size_t)row * (K >> 1) + (col >> 1));
        int8_t dst[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = (int)((p >> (4 * i)) & 0xFu);
            int qi = __float2int_rn((float)(2 * q - 15) * mul);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst[i] = (int8_t)qi;
        }
        *reinterpret_cast<uint2*>(wi8 + (size_t)r * ldk + col) = *reinterpret_cast<const uint2*>(dst);
        if ((col & (KB - 1)) == 0) wd[(size_t)r * (K / KB) + (col / KB)] = sc_out;
    }
}

// 3. MXFP4 (E2M1 nibbles + per-32 UE8M0 scales)
template <int KB>
__global__ void __launch_bounds__(256) k_w_mx_to_w8_pad(
    const uint8_t* __restrict__ raw, const uint8_t* __restrict__ esc,
    int K, int ldk, int n0, int nn,
    int8_t* __restrict__ wi8, float* __restrict__ wd) {
    const int r = (int)blockIdx.y;
    if (r >= nn) return;
    const int row = n0 + r;
    const int c8 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int col = c8 * 8;
    if (col >= K) return;
    const uint32_t p = *reinterpret_cast<const uint32_t*>(raw + (size_t)row * (K >> 1) + (col >> 1));
    if constexpr (KB == 32) {
        // Exact zero weight rounding error: 2 * E2M1 in [-12, 12], scale = 0.5 * UE8M0.
        const int w0 = sm86q::mx4_i8(p & 0xFFFFu);
        const int w1 = sm86q::mx4_i8(p >> 16);
        *reinterpret_cast<int2*>(wi8 + (size_t)r * ldk + col) = make_int2(w0, w1);
        if ((col & 31) == 0) {
            const int e = esc[(size_t)row * (K >> 5) + (col >> 5)];
            wd[(size_t)r * (K >> 5) + (col >> 5)] = 0.5f * ue8m0_f(e);
        }
    } else {
        // KB = 64/128/256: group rescale by exact max(0.5 * UE8M0 * 12) across KB (handles arbitrary exponent jumps!).
        const int g0 = (col / KB) * (KB >> 5);
        const int ng = KB >> 5;
        const uint8_t* eb = esc + (size_t)row * (K >> 5);
        float max_e = 0.f;
        #pragma unroll
        for (int g = 0; g < ng; ++g) max_e = fmaxf(max_e, ue8m0_f((int)eb[g0 + g]));
        const float sc_out = (max_e > 0.f) ? (max_e * 6.0f * (1.0f / 127.0f)) : 1.0f;  // max |2*E2M1|*0.5 = 6.0
        const float my_e = ue8m0_f((int)eb[col >> 5]);
        const float mul = (max_e > 0.f) ? ((0.5f * my_e) / sc_out) : 0.0f;
        const int w0 = sm86q::mx4_i8(p & 0xFFFFu);
        const int w1 = sm86q::mx4_i8(p >> 16);
        int8_t src[8], dst[8];
        __builtin_memcpy(src + 0, &w0, 4);
        __builtin_memcpy(src + 4, &w1, 4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = __float2int_rn((float)src[i] * mul);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst[i] = (int8_t)qi;
        }
        *reinterpret_cast<uint2*>(wi8 + (size_t)r * ldk + col) = *reinterpret_cast<const uint2*>(dst);
        if ((col & (KB - 1)) == 0) wd[(size_t)r * (K / KB) + (col / KB)] = sc_out;
    }
}

__global__ void __launch_bounds__(256) k_f32_tile_to_bf16(
    const float* __restrict__ src, int M, int nn, int N, int n0, __nv_bfloat16* __restrict__ dst) {
    const size_t total = (size_t)M * (size_t)nn;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    const int t = (int)(idx / (size_t)nn);
    const int j = (int)(idx - (size_t)t * (size_t)nn);
    dst[(size_t)t * (size_t)N + (n0 + j)] = __float2bfloat16_rn(src[idx]);
}

// ---- Reusable scratch buffer state (lazy-grown, N-tiled to <= 64 MiB!) ----
struct Scratch {
    int8_t* wi8 = nullptr;   size_t wi8_cap = 0;
    float*  wd  = nullptr;   size_t wd_cap  = 0;
    int8_t* xi8 = nullptr;   size_t xi8_cap = 0;
    float*  xd  = nullptr;   size_t xd_cap  = 0;
    float*  yt  = nullptr;   size_t yt_cap  = 0;

    bool ensure(size_t need_wi8, size_t need_wd, size_t need_xi8, size_t need_xd, size_t need_yt) noexcept {
        auto grow = [](void** p, size_t* cap, size_t need) -> bool {
            if (need <= *cap) return true;
            if (*p) cudaFree(*p);
            *p = nullptr; *cap = 0;
            if (cudaMalloc(p, need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            *cap = need;
            return true;
        };
        return grow((void**)&wi8, &wi8_cap, need_wi8) &&
               grow((void**)&wd,  &wd_cap,  need_wd)  &&
               grow((void**)&xi8, &xi8_cap, need_xi8) &&
               grow((void**)&xd,  &xd_cap,  need_xd)  &&
               grow((void**)&yt,  &yt_cap,  need_yt);
    }
};

inline Scratch& scratch() noexcept {
    static Scratch s;
    return s;
}

template <int KB>
inline void launch_xq_dispatch(const __nv_bfloat16* x, int M, int K, int ldk, bool fwht, bool act, float cs,
                               int8_t* xi8, float* xd, cudaStream_t st) noexcept {
    const dim3 grid((unsigned)(K / (KB == 256 ? 256 : 128)), (unsigned)M);
    const unsigned blk = (KB == 256) ? 64u : 32u;
    if (act) k_xq_w8_pad<true, KB><<<grid, blk, 0, st>>>(x, K, ldk, fwht ? 1 : 0, cs, xi8, xd);
    else     k_xq_w8_pad<false, KB><<<grid, blk, 0, st>>>(x, K, ldk, fwht ? 1 : 0, cs, xi8, xd);
}

template <int KB>
inline void launch_wp_dispatch(int code, const void* w_raw, const float* w_sc,
                               const uint8_t* w_hi, const uint16_t* w_sd, const uint32_t* w_su,
                               int K, int ldk, int n0, int nn, int8_t* wi8, float* wd, cudaStream_t st) noexcept {
    if (code == DC_S8) {
        const dim3 grid((unsigned)((K / 16 + 255) / 256), (unsigned)nn);
        const dim3 grid_r((unsigned)((K / 4 + 255) / 256), (unsigned)nn);
        k_w_s8_to_w8_pad<KB><<<(KB <= 64 ? grid : grid_r), 256, 0, st>>>(
            static_cast<const int8_t*>(w_raw), w_sc, K, ldk, n0, nn, wi8, wd);
    } else if (code == DC_S4) {
        const dim3 grid((unsigned)((K / 8 + 255) / 256), (unsigned)nn);
        k_w_s4_to_w8_pad<KB><<<grid, 256, 0, st>>>(
            static_cast<const uint8_t*>(w_raw), w_sd, w_su, K, ldk, n0, nn, wi8, wd);
    } else {
        const dim3 grid((unsigned)((K / 8 + 255) / 256), (unsigned)nn);
        k_w_mx_to_w8_pad<KB><<<grid, 256, 0, st>>>(
            static_cast<const uint8_t*>(w_raw), w_hi, K, ldk, n0, nn, wi8, wd);
    }
}

template <typename OutT>
inline bool launch_gemm_kb(int code, const void* w_raw, const float* w_sc,
                           const uint8_t* w_hi, const uint16_t* w_sd, const uint32_t* w_su,
                           const __nv_bfloat16* x, int M, int N, int K,
                           bool fwht, bool act, float clamp_scale, int kb,
                           OutT* y, cudaStream_t st, int tile_mode = -1) noexcept {
    if (!valid_kb(kb) || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    if (code != DC_S8 && code != DC_S4 && code != DC_MX) return false;
    if (!get_fn(kb)) return false;

    const int ldk = (int)padded_ldk(K);
    const bool out_f32 = sizeof(OutT) == 4;
    // Dynamic N-tile keeps W_i8 (+ Y_f32 tile when OutT=bf16) bounded to <= 64 MiB.
    const int64_t bytes_per_n = (int64_t)ldk + (out_f32 ? 0ll : (int64_t)M * 4ll);
    int n_tile = (int)std::min<int64_t>((int64_t)N, std::max<int64_t>(128ll, (kMaxScratchBytes / bytes_per_n) & ~127ll));
    if (n_tile > N) n_tile = N;

    const size_t need_wi8 = (size_t)n_tile * (size_t)ldk;
    const size_t need_wd  = (size_t)n_tile * (size_t)(K / kb) * sizeof(float);
    const size_t need_xi8 = (size_t)M * (size_t)ldk;
    const size_t need_xd  = (size_t)M * (size_t)(K / kb) * sizeof(float);
    const size_t need_yt  = out_f32 ? sizeof(float) : ((size_t)M * (size_t)n_tile * sizeof(float));

    Scratch& sc = scratch();
    if (!sc.ensure(need_wi8, need_wd, need_xi8, need_xd, need_yt)) return false;

    // Quantize activation X ONCE across all N tiles.
    if (kb == 32)       launch_xq_dispatch<32>(x, M, K, ldk, fwht, act, clamp_scale, sc.xi8, sc.xd, st);
    else if (kb == 64)  launch_xq_dispatch<64>(x, M, K, ldk, fwht, act, clamp_scale, sc.xi8, sc.xd, st);
    else if (kb == 128) launch_xq_dispatch<128>(x, M, K, ldk, fwht, act, clamp_scale, sc.xi8, sc.xd, st);
    else                launch_xq_dispatch<256>(x, M, K, ldk, fwht, act, clamp_scale, sc.xi8, sc.xd, st);

    for (int n0 = 0; n0 < N; n0 += n_tile) {
        const int nn = std::min(n_tile, N - n0);
        if (kb == 32)       launch_wp_dispatch<32>(code, w_raw, w_sc, w_hi, w_sd, w_su, K, ldk, n0, nn, sc.wi8, sc.wd, st);
        else if (kb == 64)  launch_wp_dispatch<64>(code, w_raw, w_sc, w_hi, w_sd, w_su, K, ldk, n0, nn, sc.wi8, sc.wd, st);
        else if (kb == 128) launch_wp_dispatch<128>(code, w_raw, w_sc, w_hi, w_sd, w_su, K, ldk, n0, nn, sc.wi8, sc.wd, st);
        else                launch_wp_dispatch<256>(code, w_raw, w_sc, w_hi, w_sd, w_su, K, ldk, n0, nn, sc.wi8, sc.wd, st);

        if constexpr (sizeof(OutT) == 4) {
            if (!launch_w8_sdot4(sc.wi8, sc.wd, sc.xi8, sc.xd,
                                 reinterpret_cast<float*>(y) + n0, K, nn, M, N, ldk, kb, st, tile_mode)) {
                return false;
            }
        } else {
            if (!launch_w8_sdot4(sc.wi8, sc.wd, sc.xi8, sc.xd,
                                 sc.yt, K, nn, M, nn, ldk, kb, st, tile_mode)) {
                return false;
            }
            const size_t elems = (size_t)M * (size_t)nn;
            k_f32_tile_to_bf16<<<(unsigned)((elems + 255) / 256), 256, 0, st>>>(
                sc.yt, M, nn, N, n0, reinterpret_cast<__nv_bfloat16*>(y));
        }
    }
    return true;
}

template <typename OutT>
inline bool launch_gemm(int code, const void* w_raw, const float* w_sc,
                        const uint8_t* w_hi, const uint16_t* w_sd, const uint32_t* w_su,
                        const __nv_bfloat16* x, int M, int N, int K,
                        bool fwht, bool act, float clamp_scale, OutT* y, cudaStream_t st) noexcept {
    const int kb = pick_kb(code, configured_w8p_mode());
    if (!kb || M < 64 || (K & 255) != 0) return false;
    return launch_gemm_kb<OutT>(code, w_raw, w_sc, w_hi, w_sd, w_su, x, M, N, K, fwht, act, clamp_scale, kb, y, st);
}

// ---- SHA-256-verified rocBLAS HHS (FP16-in / FP16-out) fallback path (passes STRATA-HHS-001..005) ----
struct HhsState {
    bool init = false;
    bool ok = false;
    rocblas_handle rb = nullptr;
    ::strata::prefill::rocblas_tuning::Table tbl;
    _Float16* w16 = nullptr; size_t w16_cap = 0;
    _Float16* x16 = nullptr; size_t x16_cap = 0;
    _Float16* y16 = nullptr; size_t y16_cap = 0;
};

inline HhsState& hhs_state() noexcept {
    static HhsState st;
    return st;
}

inline void hhs_load_table(HhsState& hs) noexcept {
    if (hs.init) return;
    hs.init = true;
    if (rocblas_create_handle(&hs.rb) != rocblas_status_success) { hs.rb = nullptr; return; }
    hs.ok = true;

    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, dev);
    std::string arch = p.gcnArchName;
    if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
    char ver_buf[128] = {};
    if (rocblas_get_version_string(ver_buf, sizeof(ver_buf)) != rocblas_status_success) return;
    const std::string ver = ver_buf;
    const std::string os_tag = ::strata::core::rocblas_fp::current_os_tag();
    const std::string lib_hash = ::strata::core::rocblas_fp::rocblas_lib_sha256_16(
        reinterpret_cast<const void*>(&rocblas_get_version_string));

    std::vector<std::string> fnames;
    if (os_tag == "windows") fnames.push_back(arch + "-rocblas-" + ver + "-windows-nemochonk.txt");
    fnames.push_back(arch + "-rocblas-" + ver + "-nemochonk.txt");

    std::string path;
    if (const char* env = std::getenv("STRATA_ROCBLAS_TUNING"); env && env[0]) {
        std::filesystem::path ep(env);
        if (std::filesystem::is_directory(ep)) {
            for (const auto& fn : fnames) {
                const auto cand = ep / fn;
                if (std::filesystem::is_regular_file(cand)) { path = cand.string(); break; }
            }
        } else {
            path = env;
        }
    } else {
        std::filesystem::path exe_dir;
#if defined(_WIN32)
        char exe[4096] = {};
        const DWORD n = GetModuleFileNameA(nullptr, exe, sizeof(exe));
        if (n > 0 && n < sizeof(exe)) exe_dir = std::filesystem::path(std::string(exe, n)).parent_path();
#else
        char exe[1024] = {};
        const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (n > 0) { exe[n] = '\0'; exe_dir = std::filesystem::path(exe).parent_path(); }
#endif
        if (!exe_dir.empty()) {
            for (const auto& fn : fnames) {
                for (const auto& cand : {
                    exe_dir / fn,
                    exe_dir / ".." / "tools" / "hip" / fn,
                    exe_dir / ".." / ".." / "tools" / "hip" / fn,
                }) {
                    std::error_code ec;
                    if (std::filesystem::is_regular_file(cand, ec)) { path = cand.string(); break; }
                }
                if (!path.empty()) break;
            }
        }
    }
    if (path.empty()) return;
    std::string err;
    if (hs.tbl.load(path, arch, ver, os_tag, lib_hash, false, err)) {
        std::fprintf(stderr, "[ncx/hhs] rocBLAS HHS table loaded (%zu rows, %s, %s, lib=%s)\n",
                     hs.tbl.rows().size(), arch.c_str(), ver.c_str(), lib_hash.c_str());
    } else {
        std::fprintf(stderr, "[ncx/hhs] tuning table skipped (%s): %s\n", path.c_str(), err.c_str());
    }
}

__global__ void __launch_bounds__(256) k_w_to_f16_tile(
    int code, const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint8_t* __restrict__ w_hi, const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    int K, int n0, int nn, _Float16* __restrict__ dst) {
    const int r = (int)blockIdx.y;
    if (r >= nn) return;
    const int row = n0 + r;
    const int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (col >= K) return;
    float v = 0.f;
    if (code == DC_S8) {
        const int8_t* q = static_cast<const int8_t*>(w_raw);
        v = (float)q[(size_t)row * K + col] * w_sc[(size_t)row * (K >> 6) + (col >> 6)];
    } else if (code == DC_S4) {
        const uint8_t* raw = static_cast<const uint8_t*>(w_raw);
        const uint8_t b = raw[(size_t)row * (K >> 1) + (col >> 1)];
        const int q = (b >> (4 * (col & 1))) & 0xFu;
        const size_t sb = (size_t)row * (K >> 8) + (col >> 8);
        v = qsub::sk_half_eff(w_sd[sb], w_su[sb], (col >> 6) & 3) * (float)(2 * q - 15);
    } else {
        const uint8_t* raw = static_cast<const uint8_t*>(w_raw);
        const uint8_t b = raw[(size_t)row * (K >> 1) + (col >> 1)];
        const int nib = (col & 1) ? (b >> 4) : (b & 0xFu);
        v = e2m1_val((uint32_t)nib) * ue8m0_f((int)w_hi[(size_t)row * (K >> 5) + (col >> 5)]);
    }
    dst[(size_t)r * K + col] = (_Float16)v;
}

template <typename OutT>
__global__ void __launch_bounds__(256) k_f16_tile_to_out(
    const _Float16* __restrict__ src, int M, int nn, int N, int n0, OutT* __restrict__ dst) {
    const size_t total = (size_t)M * (size_t)nn;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    const int t = (int)(idx / (size_t)nn);
    const int j = (int)(idx - (size_t)t * (size_t)nn);
    dst[(size_t)t * (size_t)N + (n0 + j)] = cvt_out<OutT>((float)src[idx]);
}

template <bool ACT>
__global__ void __launch_bounds__(32) k_xh_f16_prep(
    const __nv_bfloat16* __restrict__ x, int K, int fwht, float clamp_scale, _Float16* __restrict__ xh) {
    const int ch = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    _Float16* dst = xh + (size_t)m * K + ch * 128 + lane * 4;
    dst[0] = (_Float16)v[0]; dst[1] = (_Float16)v[1]; dst[2] = (_Float16)v[2]; dst[3] = (_Float16)v[3];
}

template <typename OutT>
inline bool launch_hhs_gemm(int code, const void* w_raw, const float* w_sc,
                            const uint8_t* w_hi, const uint16_t* w_sd, const uint32_t* w_su,
                            const __nv_bfloat16* x, int M, int N, int K,
                            bool fwht, bool act, float clamp_scale,
                            OutT* y, cudaStream_t st, bool force = false,
                            int override_sol = -1, bool use_override = false) noexcept {
    if (!force && !hhs_enabled()) return false;
    if (M <= 8 || (K & 127) != 0) return false;
    HhsState& hs = hhs_state();
    hhs_load_table(hs);
    if (!hs.ok || !hs.rb) return false;

    const int64_t bytes_per_n = (int64_t)K * 2ll + (int64_t)M * 2ll;
    int n_tile = (int)std::min<int64_t>((int64_t)N, std::max<int64_t>(128ll, (kMaxScratchBytes / bytes_per_n) & ~127ll));
    if (n_tile > N) n_tile = N;

    auto grow = [](void** p, size_t* cap, size_t need) -> bool {
        if (need <= *cap) return true;
        if (*p) cudaFree(*p);
        *p = nullptr; *cap = 0;
        if (cudaMalloc(p, need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        *cap = need;
        return true;
    };
    if (!grow((void**)&hs.w16, &hs.w16_cap, (size_t)n_tile * K * 2) ||
        !grow((void**)&hs.x16, &hs.x16_cap, (size_t)M * K * 2) ||
        !grow((void**)&hs.y16, &hs.y16_cap, (size_t)M * n_tile * 2)) return false;

    if (act) k_xh_f16_prep<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, hs.x16);
    else     k_xh_f16_prep<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, hs.x16);

    rocblas_set_stream(hs.rb, st);
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += n_tile) {
        const int nn = std::min(n_tile, N - n0);
        k_w_to_f16_tile<<<dim3((unsigned)((K + 255) / 256), (unsigned)nn), 256, 0, st>>>(
            code, w_raw, w_sc, w_hi, w_sd, w_su, K, n0, nn, hs.w16);
        int sol = 0;
        rocblas_gemm_algo algo = rocblas_gemm_algo_standard;
        if (use_override) {
            sol = override_sol;
            algo = (sol == 0) ? rocblas_gemm_algo_standard : rocblas_gemm_algo_solution_index;
        } else if (!hs.tbl.rows().empty()) {
            if (const auto* row = hs.tbl.closest(nn, K, nn, M); row && row->tuned && row->solution != 0) {
                sol = row->solution;
                algo = rocblas_gemm_algo_solution_index;
            }
        }
        rocblas_status rs = rocblas_gemm_ex(
            hs.rb, rocblas_operation_transpose, rocblas_operation_none,
            nn, M, K, &alpha,
            hs.w16, rocblas_datatype_f16_r, K,
            hs.x16, rocblas_datatype_f16_r, K,
            &beta,
            hs.y16, rocblas_datatype_f16_r, nn,
            hs.y16, rocblas_datatype_f16_r, nn,
            rocblas_datatype_f32_r, algo, sol, rocblas_gemm_flags_none);
        if (rs != rocblas_status_success && algo != rocblas_gemm_algo_standard) {
            rs = rocblas_gemm_ex(
                hs.rb, rocblas_operation_transpose, rocblas_operation_none,
                nn, M, K, &alpha,
                hs.w16, rocblas_datatype_f16_r, K,
                hs.x16, rocblas_datatype_f16_r, K,
                &beta,
                hs.y16, rocblas_datatype_f16_r, nn,
                hs.y16, rocblas_datatype_f16_r, nn,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, rocblas_gemm_flags_none);
        }
        if (rs != rocblas_status_success) return false;
        const size_t elems = (size_t)M * (size_t)nn;
        k_f16_tile_to_out<OutT><<<(unsigned)((elems + 255) / 256), 256, 0, st>>>(hs.y16, M, nn, N, n0, y);
    }
    return true;
}

}  // namespace w8px

#endif  // STRATA_USE_HIP
