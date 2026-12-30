// ncx_hip_sdot8_s4s3.cuh - Opt-in RDNA2 (gfx1030/1031/1032) W4A4 sdot8 (v_dot8_i32_i4, 129.2T peak)
// with FWHT128 + sparse outlier residual split for uniform-grid S4_K (trunk) and S3_K (Compact experts).
// Included inside namespace nemochonk after nemochonk_hip_w8_sdot4.cuh (caller includes ncx_sdot8_pad_hsaco.hpp).
//
// Zero-regression controls (default OFF until KL/L0/greedy gated on real Ultra/Compact pack):
//   NCX_RDNA2_S8_W4A4    = 0 | 64 | 256   (0 = off; 64 = exact S4_K/S3_K weight grid; 256 = coarser rescaled)
//   NCX_RDNA2_S8_OUTLIER = 0 | 1          (default 1 when W4A4 enabled; sparse FP32 residual correction for spikes)
//   NCX_RDNA2_S8_TAU     = float          (clip threshold as fraction of block amax, default 0.55)
//
// NOTE: Native MXFP4 (E2M1) is NOT routed here — 2*E2M1 reaches +-12 nonlinearly, so exact 2-pass sdot8
// has the same 64.6T peak as 1-pass sdot4 w8_sdot4_32 while losing A8 precision.
#pragma once

#if defined(STRATA_USE_HIP)

namespace sdot8x {

constexpr int64_t kMaxScratchBytes = 48ll * 1024ll * 1024ll;

inline int64_t padded_ldk_b(int64_t K) noexcept {
    const int64_t kb = K >> 1;
    return ((kb & 255) == 0) ? (kb + 32) : kb;  // breaks 256-byte/512-element power-of-2 aliasing
}

inline int configured_mode() noexcept {
    static const int m = []() -> int {
        const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_RDNA2_S8_W4A4", "NCX_RDNA2_S8_W4A4");
        if (!v || !v[0] || std::strcmp(v, "0") == 0) return 0;
        const int kb = std::atoi(v);
        return (kb == 64 || kb == 256) ? kb : 0;
    }();
    return m;
}

inline bool outlier_enabled() noexcept {
    static const bool on = []() -> bool {
        const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_RDNA2_S8_OUTLIER", "NCX_RDNA2_S8_OUTLIER");
        return v == nullptr || (v[0] != '\0' && v[0] != '0');
    }();
    return on;
}

inline float outlier_tau() noexcept {
    static const float t = []() -> float {
        const char* v = NEMOCHONK_GETENV("STRATA_NEMOCHONK_RDNA2_S8_TAU", "NCX_RDNA2_S8_TAU");
        if (!v || !v[0]) return 0.55f;
        const float f = (float)std::atof(v);
        return (f > 0.1f && f <= 1.0f) ? f : 0.55f;
    }();
    return t;
}

struct ModState {
    bool tried = false;
    hipModule_t mods[2] = {};
    hipFunction_t fns[2] = {};  // 0->64, 1->256
};

inline hipFunction_t get_fn(int kb) noexcept {
    const int slot = (kb == 64) ? 0 : (kb == 256) ? 1 : -1;
    if (slot < 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return nullptr;
    static ModState states[8];
    ModState& ms = states[dev];
    if (!ms.tried) {
        ms.tried = true;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            (void)hipGetLastError();
            return nullptr;
        }
        const uint8_t* imgs[2] = {};
        if (w8_sdot4::w8_prim::arch_name_is(prop.gcnArchName, "gfx1030")) {
            imgs[0] = sdot8_hsaco::k_s4s3_sdot8_q4_64_pad_hsaco;
            imgs[1] = sdot8_hsaco::k_s4s3_sdot8_q4_256_pad_hsaco;
        } else if (w8_sdot4::w8_prim::arch_name_is(prop.gcnArchName, "gfx1031")) {
            imgs[0] = sdot8_hsaco::gfx1031::k_s4s3_sdot8_q4_64_pad_hsaco;
            imgs[1] = sdot8_hsaco::gfx1031::k_s4s3_sdot8_q4_256_pad_hsaco;
        } else if (w8_sdot4::w8_prim::arch_name_is(prop.gcnArchName, "gfx1032")) {
            imgs[0] = sdot8_hsaco::gfx1032::k_s4s3_sdot8_q4_64_pad_hsaco;
            imgs[1] = sdot8_hsaco::gfx1032::k_s4s3_sdot8_q4_256_pad_hsaco;
        } else {
            return nullptr;
        }
        const char* syms[2] = {
            "s4s3_sdot8_q4_64_128x128_pad_f32",
            "s4s3_sdot8_q4_256_128x128_pad_f32",
        };
        for (int i = 0; i < 2; ++i) {
            if (hipModuleLoadData(&ms.mods[i], imgs[i]) != hipSuccess ||
                hipModuleGetFunction(&ms.fns[i], ms.mods[i], syms[i]) != hipSuccess) {
                ms.fns[i] = nullptr;
                (void)hipGetLastError();
            }
        }
    }
    return ms.fns[slot];
}

struct __attribute__((packed)) KernArgsS8 {
    const void* W_q4;
    const void* W_d;
    const void* X_q4;
    const void* X_d;
    const void* X_s;
    void* Y_f32;
    int32_t K;
    int32_t N;
    int32_t T;
    int32_t ldy;
    int32_t ldk_b;
};

inline bool launch_sdot8(const uint8_t* W_q4, const float* W_d,
                         const uint8_t* X_q4, const float* X_d, const float* X_s,
                         float* Y_f32, int K, int N, int T, int ldy, int ldk_b,
                         int kb, cudaStream_t st) noexcept {
    hipFunction_t fn = get_fn(kb);
    if (!fn || K <= 0 || N <= 0 || T <= 0 || (K % kb) != 0 || (ldk_b & 7) != 0) return false;
    KernArgsS8 args{W_q4, W_d, X_q4, X_d, X_s, Y_f32, K, N, T, ldy, ldk_b};
    size_t sz = sizeof(args);
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
    return hipModuleLaunchKernel(fn, (unsigned)((N + 127) / 128), (unsigned)((T + 127) / 128), 1,
                                 256, 1, 1, 0, st, nullptr, config) == hipSuccess;
}

// ---- Fused activation prep: BF16 -> optional relu^2 -> FWHT128 -> Q4 [-7,7] + optional sparse outliers ----
template <bool ACT, int KB>
__global__ void __launch_bounds__(KB == 256 ? 64 : 32) k_xq_q4_fwht_pad(
    const __nv_bfloat16* __restrict__ x, int K, int ldk_b, int fwht, float clamp_scale,
    int has_bias, int do_outlier, float tau,
    uint8_t* __restrict__ x_q4, float* __restrict__ x_d, float* __restrict__ x_s,
    int* __restrict__ out_m, int* __restrict__ out_k, float* __restrict__ out_r,
    int* __restrict__ out_cnt, int max_out) {
    const int m = (int)blockIdx.y;
    const int ch_blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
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
    if constexpr (KB == 64) {
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    } else {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        __shared__ float sm_a[2];
        if (lane == 0) sm_a[wid] = amax;
        __syncthreads();
        amax = fmaxf(sm_a[0], sm_a[1]);
    }

    const float clip = do_outlier ? (amax * tau) : amax;
    const float sc = (clip > 0.f) ? (clip * (1.0f / 7.0f)) : 1.0f;
    const float inv = (clip > 0.f) ? (7.0f / clip) : 0.0f;
    int qs[4];
    int sum4 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float vc = fmaxf(-clip, fminf(clip, v[i]));
        int q = __float2int_rn(vc * inv);
        if (q > 7) q = 7;
        if (q < -7) q = -7;
        qs[i] = q;
        sum4 += q;
        if (do_outlier) {
            const float res = v[i] - (float)q * sc;
            if (fabsf(res) > clip * (1.0f / 7.0f) * 1.15f && fabsf(v[i]) > clip) {
                const int idx = nemochonk_atomic_add_agent(out_cnt, 1);
                if (idx < max_out) {
                    out_m[idx] = m;
                    out_k[idx] = k_base + lane * 4 + i;
                    out_r[idx] = res;
                }
            }
        }
    }
    uint8_t pb[2];
    pb[0] = (uint8_t)((qs[0] & 0xF) | ((qs[1] & 0xF) << 4));
    pb[1] = (uint8_t)((qs[2] & 0xF) | ((qs[3] & 0xF) << 4));
    *reinterpret_cast<uint16_t*>(x_q4 + (size_t)m * ldk_b + ((k_base + lane * 4) >> 1)) =
        *reinterpret_cast<const uint16_t*>(pb);

    if constexpr (KB == 64) {
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum4 += __shfl_xor_sync(0xffffffffu, sum4, o);
        if ((lane & 15) == 0) {
            const size_t sidx = (size_t)m * (K >> 6) + ch_blk * 2 + (lane >> 4);
            x_d[sidx] = sc;
            x_s[sidx] = has_bias ? (0.5f * sc * (float)sum4) : 0.f;
        }
    } else {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum4 += __shfl_xor_sync(0xffffffffu, sum4, o);
        __shared__ int sm_s[2];
        if (lane == 0) sm_s[wid] = sum4;
        __syncthreads();
        if (tid == 0) {
            const size_t sidx = (size_t)m * (K >> 8) + ch_blk;
            x_d[sidx] = sc;
            x_s[sidx] = has_bias ? (0.5f * sc * (float)(sm_s[0] + sm_s[1])) : 0.f;
        }
    }
}

// ---- Exact S4_K -> padded signed 4-bit (1-cycle XOR 0x88888888, zero weight error at KB=64!) ----
template <int KB>
__global__ void __launch_bounds__(256) k_w_s4_to_q4_pad(
    const uint8_t* __restrict__ raw, const uint16_t* __restrict__ sd, const uint32_t* __restrict__ su,
    int K, int ldk_b, int n0, int nn,
    uint8_t* __restrict__ wq4, float* __restrict__ wd) {
    const int r = (int)blockIdx.y;
    if (r >= nn) return;
    const int row = n0 + r;
    const int c8 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int col = c8 * 8;
    if (col >= K) return;
    const uint32_t p = *reinterpret_cast<const uint32_t*>(raw + (size_t)row * (K >> 1) + (col >> 1));
    const size_t sb = (size_t)row * (K >> 8) + (col >> 8);
    if constexpr (KB == 64) {
        // Exact: w4 = q - 8 via 1-cycle XOR, W_d = 2 * eff_w, paired with X_s = 0.5 * d_x * sum(x4).
        *reinterpret_cast<uint32_t*>(wq4 + (size_t)r * ldk_b + (col >> 1)) = p ^ 0x88888888u;
        if ((col & 63) == 0) wd[(size_t)r * (K >> 6) + (col >> 6)] = 2.0f * qsub::sk_half_eff(sd[sb], su[sb], (col >> 6) & 3);
    } else {
        // KB=256: symmetric rescale into [-7, +7] (X_s = 0).
        const uint16_t db = sd[sb];
        const uint32_t u4 = su[sb];
        const float max_e = fmaxf(fmaxf(fabsf(qsub::sk_half_eff(db, u4, 0)), fabsf(qsub::sk_half_eff(db, u4, 1))),
                                  fmaxf(fabsf(qsub::sk_half_eff(db, u4, 2)), fabsf(qsub::sk_half_eff(db, u4, 3))));
        const float sc_out = (max_e > 0.f) ? (max_e * 15.0f * (1.0f / 7.0f)) : 1.0f;
        const float eff = qsub::sk_half_eff(db, u4, (col >> 6) & 3);
        const float mul = (max_e > 0.f) ? (eff / sc_out) : 0.0f;
        uint8_t out_b[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int q0 = (int)((p >> (8 * b)) & 0xFu);
            const int q1 = (int)((p >> (8 * b + 4)) & 0xFu);
            int r0 = __float2int_rn((float)(2 * q0 - 15) * mul);
            int r1 = __float2int_rn((float)(2 * q1 - 15) * mul);
            r0 = max(-7, min(7, r0));
            r1 = max(-7, min(7, r1));
            out_b[b] = (uint8_t)((r0 & 0xF) | ((r1 & 0xF) << 4));
        }
        *reinterpret_cast<uint32_t*>(wq4 + (size_t)r * ldk_b + (col >> 1)) = *reinterpret_cast<const uint32_t*>(out_b);
        if ((col & 255) == 0) wd[(size_t)r * (K >> 8) + (col >> 8)] = sc_out;
    }
}

// ---- Exact S3_K -> padded signed 4-bit (2q - 7 in [-7, +7], 100% symmetric, ZERO bias at KB=64!) ----
__global__ void __launch_bounds__(256) k_w_s3_to_q4_pad64(
    const uint8_t* __restrict__ raw, const uint8_t* __restrict__ hi,
    const uint16_t* __restrict__ sd, const uint32_t* __restrict__ su,
    int K, int ldk_b, int n0, int nn,
    uint8_t* __restrict__ wq4, float* __restrict__ wd) {
    const int r = (int)blockIdx.y;
    if (r >= nn) return;
    const int row = n0 + r;
    const int c8 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int col = c8 * 8;
    if (col >= K) return;
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(raw + (size_t)row * (K >> 2) + (col >> 2));
    const uint8_t hb = hi[(size_t)row * (K >> 3) + (col >> 3)];
    uint8_t out_b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q0 = (int)(((lo >> (4 * i)) & 3u) | (((hb >> (2 * i)) & 1u) << 2));
        const int q1 = (int)(((lo >> (4 * i + 2)) & 3u) | (((hb >> (2 * i + 1)) & 1u) << 2));
        out_b[i] = (uint8_t)(((2 * q0 - 7) & 0xF) | (((2 * q1 - 7) & 0xF) << 4));
    }
    *reinterpret_cast<uint32_t*>(wq4 + (size_t)r * ldk_b + (col >> 1)) = *reinterpret_cast<const uint32_t*>(out_b);
    if ((col & 63) == 0) {
        const size_t sb = (size_t)row * (K >> 8) + (col >> 8);
        wd[(size_t)r * (K >> 6) + (col >> 6)] = qsub::sk_half_eff(sd[sb], su[sb], (col >> 6) & 3);
    }
}

// ---- Sparse 1% outlier residual fix: Y[m, n] += sum_outliers r * W[n, k] ----
__global__ void __launch_bounds__(256) k_outlier_fix(
    const uint8_t* __restrict__ wq4, const float* __restrict__ wd,
    int kb, int has_bias, int ldk_b, int K, int nn, int ldy,
    const int* __restrict__ out_m, const int* __restrict__ out_k, const float* __restrict__ out_r,
    const int* __restrict__ out_cnt, int max_out, float* __restrict__ y_tile) {
    const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (r >= nn) return;
    const int cnt = min(*out_cnt, max_out);
    if (cnt <= 0) return;
    const int n_kb = K / kb;
    for (int i = 0; i < cnt; ++i) {
        const int m = out_m[i];
        const int k = out_k[i];
        const float res = out_r[i];
        const uint8_t b = wq4[(size_t)r * ldk_b + (k >> 1)];
        int nib = (k & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
        if (nib & 8) nib -= 16;  // sign-extend 4-bit two's complement [-8, 7]
        const float w = wd[(size_t)r * n_kb + k / kb] * ((float)nib + (has_bias ? 0.5f : 0.f));
        y_tile[(size_t)m * ldy + r] += res * w;
    }
}

struct Scratch {
    uint8_t* wq4 = nullptr; size_t wq4_cap = 0;
    float*   wd  = nullptr; size_t wd_cap  = 0;
    uint8_t* xq4 = nullptr; size_t xq4_cap = 0;
    float*   xd  = nullptr; size_t xd_cap  = 0;
    float*   xs  = nullptr; size_t xs_cap  = 0;
    float*   yt  = nullptr; size_t yt_cap  = 0;
    int*     om  = nullptr; size_t om_cap  = 0;
    int*     ok  = nullptr; size_t ok_cap  = 0;
    float*   or_ = nullptr; size_t or_cap  = 0;
    int*     oc  = nullptr;

    bool ensure(size_t n_wq4, size_t n_wd, size_t n_xq4, size_t n_xd, size_t n_yt, size_t n_out) noexcept {
        auto grow = [](void** p, size_t* cap, size_t need) -> bool {
            if (need <= *cap) return true;
            if (*p) cudaFree(*p);
            *p = nullptr; *cap = 0;
            if (cudaMalloc(p, need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            *cap = need;
            return true;
        };
        if (!oc && cudaMalloc(&oc, sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        return grow((void**)&wq4, &wq4_cap, n_wq4) &&
               grow((void**)&wd,  &wd_cap,  n_wd)  &&
               grow((void**)&xq4, &xq4_cap, n_xq4) &&
               grow((void**)&xd,  &xd_cap,  n_xd)  &&
               grow((void**)&xs,  &xs_cap,  n_xd)  &&
               grow((void**)&yt,  &yt_cap,  n_yt)  &&
               grow((void**)&om,  &om_cap,  n_out * sizeof(int)) &&
               grow((void**)&ok,  &ok_cap,  n_out * sizeof(int)) &&
               grow((void**)&or_, &or_cap,  n_out * sizeof(float));
    }
};

inline Scratch& scratch() noexcept {
    static Scratch s;
    return s;
}

template <typename OutT>
inline bool launch_gemm_kb(int code, const uint8_t* raw, const uint8_t* hi,
                           const uint16_t* sd, const uint32_t* su,
                           const __nv_bfloat16* x, int M, int N, int K,
                           bool fwht, bool act, float clamp_scale, int kb, bool do_outlier,
                           OutT* y, cudaStream_t st) noexcept {
    if ((kb != 64 && kb != 256) || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    if (code != DC_S4 && !(code == DC_S3 && kb == 64)) return false;
    if (!get_fn(kb)) return false;

    const int ldk_b = (int)padded_ldk_b(K);
    const bool out_f32 = sizeof(OutT) == 4;
    const int has_bias = (code == DC_S4 && kb == 64) ? 1 : 0;
    const int64_t bytes_per_n = (int64_t)ldk_b + (out_f32 ? 0ll : (int64_t)M * 4ll);
    int n_tile = (int)std::min<int64_t>((int64_t)N, std::max<int64_t>(128ll, (kMaxScratchBytes / bytes_per_n) & ~127ll));
    if (n_tile > N) n_tile = N;
    const int max_out = std::max(64, (int)(((int64_t)M * K) / 32));  // cap <= 3.125% sparse outliers

    Scratch& sc = scratch();
    if (!sc.ensure((size_t)n_tile * ldk_b, (size_t)n_tile * (K / kb) * 4,
                   (size_t)M * ldk_b, (size_t)M * (K / kb) * 4,
                   out_f32 ? 4 : (size_t)M * n_tile * 4, (size_t)max_out)) return false;

    if (do_outlier) cudaMemsetAsync(sc.oc, 0, sizeof(int), st);
    const float tau = outlier_tau();
    const dim3 xgrid((unsigned)(K / (kb == 256 ? 256 : 128)), (unsigned)M);
    const unsigned xblk = (kb == 256) ? 64u : 32u;
    if (kb == 64) {
        if (act) k_xq_q4_fwht_pad<true, 64><<<xgrid, xblk, 0, st>>>(x, K, ldk_b, fwht ? 1 : 0, clamp_scale, has_bias, do_outlier ? 1 : 0, tau, sc.xq4, sc.xd, sc.xs, sc.om, sc.ok, sc.or_, sc.oc, max_out);
        else     k_xq_q4_fwht_pad<false, 64><<<xgrid, xblk, 0, st>>>(x, K, ldk_b, fwht ? 1 : 0, clamp_scale, has_bias, do_outlier ? 1 : 0, tau, sc.xq4, sc.xd, sc.xs, sc.om, sc.ok, sc.or_, sc.oc, max_out);
    } else {
        if (act) k_xq_q4_fwht_pad<true, 256><<<xgrid, xblk, 0, st>>>(x, K, ldk_b, fwht ? 1 : 0, clamp_scale, has_bias, do_outlier ? 1 : 0, tau, sc.xq4, sc.xd, sc.xs, sc.om, sc.ok, sc.or_, sc.oc, max_out);
        else     k_xq_q4_fwht_pad<false, 256><<<xgrid, xblk, 0, st>>>(x, K, ldk_b, fwht ? 1 : 0, clamp_scale, has_bias, do_outlier ? 1 : 0, tau, sc.xq4, sc.xd, sc.xs, sc.om, sc.ok, sc.or_, sc.oc, max_out);
    }

    for (int n0 = 0; n0 < N; n0 += n_tile) {
        const int nn = std::min(n_tile, N - n0);
        const dim3 wgrid((unsigned)((K / 8 + 255) / 256), (unsigned)nn);
        if (code == DC_S3) {
            k_w_s3_to_q4_pad64<<<wgrid, 256, 0, st>>>(raw, hi, sd, su, K, ldk_b, n0, nn, sc.wq4, sc.wd);
        } else if (kb == 64) {
            k_w_s4_to_q4_pad<64><<<wgrid, 256, 0, st>>>(raw, sd, su, K, ldk_b, n0, nn, sc.wq4, sc.wd);
        } else {
            k_w_s4_to_q4_pad<256><<<wgrid, 256, 0, st>>>(raw, sd, su, K, ldk_b, n0, nn, sc.wq4, sc.wd);
        }
        float* y_dst = out_f32 ? (reinterpret_cast<float*>(y) + n0) : sc.yt;
        const int y_ld = out_f32 ? N : nn;
        if (!launch_sdot8(sc.wq4, sc.wd, sc.xq4, sc.xd, sc.xs, y_dst, K, nn, M, y_ld, ldk_b, kb, st)) return false;
        if (do_outlier) {
            k_outlier_fix<<<(unsigned)((nn + 255) / 256), 256, 0, st>>>(
                sc.wq4, sc.wd, kb, has_bias, ldk_b, K, nn, y_ld, sc.om, sc.ok, sc.or_, sc.oc, max_out, y_dst);
        }
        if constexpr (sizeof(OutT) != 4) {
            const size_t elems = (size_t)M * (size_t)nn;
            w8_sdot4::k_f32_tile_to_bf16<<<(unsigned)((elems + 255) / 256), 256, 0, st>>>(
                sc.yt, M, nn, N, n0, reinterpret_cast<__nv_bfloat16*>(y));
        }
    }
    return true;
}

template <typename OutT>
inline bool launch_gemm(int code, const uint8_t* raw, const uint8_t* hi,
                        const uint16_t* sd, const uint32_t* su,
                        const __nv_bfloat16* x, int M, int N, int K,
                        bool fwht, bool act, float clamp_scale, OutT* y, cudaStream_t st) noexcept {
    const int kb = configured_mode();
    if (!kb || M < 64 || (K & 255) != 0) return false;
    return launch_gemm_kb<OutT>(code, raw, hi, sd, su, x, M, N, K, fwht, act, clamp_scale, kb, outlier_enabled(), y, st);
}

}  // namespace sdot8x

#endif  // STRATA_USE_HIP

