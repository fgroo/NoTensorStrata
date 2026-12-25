// src/kernels/cuda/rdna2_sdot4_dense.cu
// Discrete RDNA2 (gfx1030/1031/1032) multi-format planar INT8 unpackers + padded-stride
// 256-thread 128x128 strided-B sdot4 GEMM runtime launcher (embedded HSACOs via hipModuleLoadData).
#include "strata/kernels/rdna2_sdot4_dense.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/rdna2_sdot4_128t_hsaco.hpp"
#include "strata/kernels/rdna2_sdot4_hsaco.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float h2f_u8(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t)(p[0] | (p[1] << 8))));
}

__device__ __forceinline__ void scale_min_k4_d(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__constant__ int8_t k_iq4nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

template <int KBLOCK>
__device__ __forceinline__ void warp_quant_store_i8(float (&v)[KBLOCK / 32],
                                                    int8_t* dst_i8, float* dst_d, int lane) {
    constexpr int NSB = KBLOCK / 32;
    float amax = 0.0f;
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) amax = fmaxf(amax, fabsf(v[sb]));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float d_out = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) {
        const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v[sb] * inv))) : 0;
        dst_i8[sb * 32 + lane] = static_cast<int8_t>(q);
    }
    if (lane == 0) *dst_d = d_out;
}

// 1 Wave32 (32 lanes) per KBLOCK (64, 128, or 256 elements). 8 warps (256 threads) per CTA.
template <int TYPE, int KBLOCK>
__global__ void k_unpack_ggml_to_w8(const uint8_t* __restrict__ blocks, int64_t row_bytes,
                                    int8_t* __restrict__ dst_i8, float* __restrict__ dst_d,
                                    int64_t N, int64_t K, int64_t ldk) {
    constexpr int NSB = KBLOCK / 32;
    const int64_t n_kb = K / KBLOCK;
    const int64_t kb_glob = ((int64_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (kb_glob >= N * n_kb) return;
    const int lane = threadIdx.x & 31;
    const int64_t row = kb_glob / n_kb;
    const int64_t kb = kb_glob % n_kb;
    const int64_t g0 = kb * NSB;
    const uint8_t* row_b = blocks + row * row_bytes;

    float v[NSB];
    if constexpr (TYPE == 8) {  // Q8_0: 34 B per 32 elems
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const uint8_t* b = row_b + (size_t)(g0 + sb) * 34;
            const float d = h2f_u8(b);
            v[sb] = d * (float)(int8_t)b[2 + lane];
        }
    } else if constexpr (TYPE == 12) {  // Q4_K: 144 B per 256 elems (load each code byte once per 64-elem pair)
        const uint8_t* b = row_b + (size_t)(g0 >> 3) * 144;
        const float d = h2f_u8(b);
        const float dmin = h2f_u8(b + 2);
        uint8_t sb_sc[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) sb_sc[i] = b[4 + i];
        const int gi0 = (int)(g0 & 7);
        if constexpr (NSB == 1) {
            const int j64 = gi0 >> 1;
            const uint8_t qb = b[16 + 32 * j64 + lane];
            int sc0, m0;
            scale_min_k4_d(gi0, sb_sc, sc0, m0);
            const int q = (gi0 & 1) ? (qb >> 4) : (qb & 0xF);
            v[0] = (d * (float)sc0) * (float)q - (dmin * (float)m0);
        } else {
#pragma unroll
            for (int p = 0; p < NSB; p += 2) {
                const int gi = gi0 + p;
                const int j64 = gi >> 1;
                const uint8_t qb = b[16 + 32 * j64 + lane];
                int sc0, m0, sc1, m1;
                scale_min_k4_d(gi, sb_sc, sc0, m0);
                v[p] = (d * (float)sc0) * (float)(qb & 0xF) - (dmin * (float)m0);
                scale_min_k4_d(gi + 1, sb_sc, sc1, m1);
                v[p + 1] = (d * (float)sc1) * (float)(qb >> 4) - (dmin * (float)m1);
            }
        }
    } else if constexpr (TYPE == 13) {  // Q5_K: 176 B per 256 elems (load each code byte once per 64-elem pair)
        const uint8_t* b = row_b + (size_t)(g0 >> 3) * 176;
        const float d = h2f_u8(b);
        const float dmin = h2f_u8(b + 2);
        uint8_t sb_sc[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) sb_sc[i] = b[4 + i];
        const uint8_t* qh = b + 16;
        const int gi0 = (int)(g0 & 7);
        const uint8_t hb = qh[lane];
        if constexpr (NSB == 1) {
            const int j64 = gi0 >> 1;
            const uint8_t qb = b[48 + 32 * j64 + lane];
            int sc0, m0;
            scale_min_k4_d(gi0, sb_sc, sc0, m0);
            const uint8_t u0 = (uint8_t)(1u << gi0);
            const int q = ((gi0 & 1) ? (qb >> 4) : (qb & 0xF)) + ((hb & u0) ? 16 : 0);
            v[0] = (d * (float)sc0) * (float)q - (dmin * (float)m0);
        } else {
#pragma unroll
            for (int p = 0; p < NSB; p += 2) {
                const int gi = gi0 + p;
                const int j64 = gi >> 1;
                const uint8_t qb = b[48 + 32 * j64 + lane];
                int sc0, m0, sc1, m1;
                scale_min_k4_d(gi, sb_sc, sc0, m0);
                const uint8_t u0 = (uint8_t)(1u << (2 * j64));
                v[p] = (d * (float)sc0) * (float)((qb & 0xF) + ((hb & u0) ? 16 : 0)) - (dmin * (float)m0);
                scale_min_k4_d(gi + 1, sb_sc, sc1, m1);
                const uint8_t u1 = (uint8_t)(1u << (2 * j64 + 1));
                v[p + 1] = (d * (float)sc1) * (float)((qb >> 4) + ((hb & u1) ? 16 : 0)) - (dmin * (float)m1);
            }
        }
    } else if constexpr (TYPE == 14) {  // Q6_K: 210 B per 256 elems
        const uint8_t* b = row_b + (size_t)(g0 >> 3) * 210;
        const float d = h2f_u8(b + 208);
        const int gi0 = (int)(g0 & 7);
        const int is = lane >> 4;
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int gi = gi0 + sb;
            const int n = gi >> 2;
            const int qu = gi & 3;
            const uint8_t* ql = b + 64 * n;
            const uint8_t* qh = b + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
            int q;
            if (qu == 0)      q = (ql[lane] & 0xF)      | (((qh[lane] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[lane + 32] & 0xF) | (((qh[lane] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[lane] >> 4)       | (((qh[lane] >> 4) & 3) << 4);
            else              q = (ql[lane + 32] >> 4)  | (((qh[lane] >> 6) & 3) << 4);
            v[sb] = d * (float)sc[is + 2 * qu] * (float)(q - 32);
        }
    } else if constexpr (TYPE == 23) {  // IQ4_XS: 136 B per 256 elems (hoist scales_l word once per warp)
        const uint8_t* b = row_b + (size_t)(g0 >> 3) * 136;
        const float d = h2f_u8(b);
        const uint16_t scales_h = (uint16_t)(b[2] | (b[3] << 8));
        const uint32_t scales_l = (uint32_t)b[4] | ((uint32_t)b[5] << 8) |
                                  ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
        const int gi0 = (int)(g0 & 7);
        const int j = lane & 15;
        const int hi = lane >> 4;
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int ib = gi0 + sb;
            const int ls = (int)(((scales_l >> (4 * ib)) & 0xfu) |
                                 (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * (float)(ls - 32);
            const uint8_t qb = b[8 + 16 * ib + j];
            const int idx = hi ? (qb >> 4) : (qb & 0xf);
            v[sb] = dl * (float)k_iq4nl_lut[idx];
        }
    }
    warp_quant_store_i8<KBLOCK>(v, dst_i8 + row * ldk + kb * KBLOCK, dst_d + kb_glob, lane);
}

template <int KBLOCK>
__global__ void k_quant_f16_to_w8(const uint16_t* __restrict__ x_f16,
                                  int8_t* __restrict__ dst_i8, float* __restrict__ dst_d,
                                  int64_t rows, int64_t K, int64_t ldk) {
    constexpr int NSB = KBLOCK / 32;
    const int64_t n_kb = K / KBLOCK;
    const int64_t kb_glob = ((int64_t)blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (kb_glob >= rows * n_kb) return;
    const int lane = threadIdx.x & 31;
    const int64_t row = kb_glob / n_kb;
    const int64_t kb = kb_glob % n_kb;
    const uint16_t* xp = x_f16 + row * K + kb * KBLOCK;
    float v[NSB];
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) {
        v[sb] = __half2float(__ushort_as_half(xp[sb * 32 + lane]));
    }
    warp_quant_store_i8<KBLOCK>(v, dst_i8 + row * ldk + kb * KBLOCK, dst_d + kb_glob, lane);
}

struct DeviceMods {
    bool init = false;
    bool ok = false;
    hipModule_t mod128[4] = {};   // 0->32, 1->64, 2->128, 3->256
    hipFunction_t fn128[4] = {};
    hipModule_t mod64t[4] = {};
    hipFunction_t fn64t[4] = {};
};

inline int kb_slot(int kb) noexcept {
    switch (kb) {
        case 32:  return 0;
        case 64:  return 1;
        case 128: return 2;
        case 256: return 3;
        default:  return -1;
    }
}

static std::mutex g_mod_mu;
static DeviceMods g_mods[16];

static DeviceMods* get_device_mods() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    auto& dm = g_mods[dev];
    if (dm.init) return dm.ok ? &dm : nullptr;
    std::lock_guard<std::mutex> lock(g_mod_mu);
    if (dm.init) return dm.ok ? &dm : nullptr;
    dm.init = true;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        !gfx_arch_is_discrete_rdna2(prop.gcnArchName)) {
        return nullptr;
    }
    const uint8_t* imgs128[4] = {
        k_w8_sdot4_q8_32_128x128_pad_hsaco,
        k_w8_sdot4_q8_64_pad_hsaco,
        k_w8_sdot4_q8_128_pad_hsaco,
        k_w8_sdot4_q8_256_pad_hsaco,
    };
    const char* syms128[4] = {
        "w8_sdot4_q8_32_128x128_pad_f32",
        "w8_sdot4_q8_64_128x128_pad_f32",
        "w8_sdot4_q8_128_128x128_pad_f32",
        "w8_sdot4_q8_256_128x128_pad_f32",
    };
    const uint8_t* imgs64t[4] = {
        k_w8_sdot4_q8_32_128t_pad_hsaco,
        k_w8_sdot4_q8_64_128t_pad_hsaco,
        k_w8_sdot4_q8_128_128t_pad_hsaco,
        k_w8_sdot4_q8_256_128t_pad_hsaco,
    };
    const char* syms64t[4] = {
        "w8_sdot4_q8_32_128x64_128t_pad_f32",
        "w8_sdot4_q8_64_128x64_128t_pad_f32",
        "w8_sdot4_q8_128_128x64_128t_pad_f32",
        "w8_sdot4_q8_256_128x64_128t_pad_f32",
    };
    bool ok_all = true;
    for (int i = 0; i < 4; ++i) {
        if (hipModuleLoadData(&dm.mod128[i], imgs128[i]) != hipSuccess ||
            hipModuleGetFunction(&dm.fn128[i], dm.mod128[i], syms128[i]) != hipSuccess) {
            dm.fn128[i] = nullptr;
            ok_all = false;
        }
    }
    if (!ok_all) {
        std::fprintf(stderr, "rdna2_sdot4_dense: failed to load embedded padded gfx1030 HSACOs on dev %d\n", dev);
        for (int i = 0; i < 4; ++i) {
            if (dm.mod128[i]) (void)hipModuleUnload(dm.mod128[i]);
            dm.mod128[i] = nullptr;
            dm.fn128[i] = nullptr;
        }
        return nullptr;
    }
    for (int i = 0; i < 4; ++i) {
        if (hipModuleLoadData(&dm.mod64t[i], imgs64t[i]) != hipSuccess ||
            hipModuleGetFunction(&dm.fn64t[i], dm.mod64t[i], syms64t[i]) != hipSuccess) {
            if (dm.mod64t[i]) (void)hipModuleUnload(dm.mod64t[i]);
            dm.mod64t[i] = nullptr;
            dm.fn64t[i] = nullptr;
            (void)hipGetLastError();
        }
    }
    dm.ok = true;
    return &dm;
}

static int configured_tile_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("STRATA_RDNA2_SDOT4_TILE");
        if (!v || !*v) return -1;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "128x128") == 0) return 0;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "128x64") == 0) return 1;
        return -1;
    }();
    return mode;
}

static int64_t ggml_row_bytes(int ggml_type, int64_t K) noexcept {
    switch (ggml_type) {
        case 8:  return (K / 32) * 34;
        case 12: return (K / 256) * 144;
        case 13: return (K / 256) * 176;
        case 14: return (K / 256) * 210;
        case 23: return (K / 256) * 136;
        default: return 0;
    }
}

inline size_t align_up(size_t x, size_t a) noexcept {
    return (x + (a - 1)) & ~(a - 1);
}

inline bool valid_kblock(int kb) noexcept {
    return kb == 32 || kb == 64 || kb == 128 || kb == 256;
}

}  // namespace

bool rdna2_sdot4_dense_direct(int ggml_type) noexcept {
    return ggml_type == 8 || ggml_type == 12 || ggml_type == 13 ||
           ggml_type == 14 || ggml_type == 23;
}

bool rdna2_sdot4_dense_supported(int ggml_type) noexcept {
    if (rdna2_sdot4_dense_direct(ggml_type)) return true;
    // All remaining block-quant formats handled by dequant_f16 (dequant_bf16.cu geometry() + iq_only()).
    switch (ggml_type) {
        case 2: case 6: case 7: case 11: case 20: case 42:
        case 16: case 17: case 18: case 19: case 21: case 22: case 29:
            return true;
        default:
            return false;
    }
}

bool rdna2_unpack_ggml_to_w8(int ggml_type, const void* W_blocks, int8_t* W_i8, float* W_d,
                             int64_t N, int64_t K, int kblock, void* stream,
                             int64_t ldk, uint16_t* tmp_f16, int64_t tmp_f16_elems) {
    if (!valid_kblock(kblock) || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    if (ldk <= 0) ldk = K;
    if (ldk < K) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int64_t n_kb = K / kblock;
    const int64_t total_kb = N * n_kb;
    const dim3 grid(static_cast<unsigned>((total_kb + 7) / 8));
    const dim3 block(256);
    const auto* wb = static_cast<const uint8_t*>(W_blocks);
    const int64_t rb = ggml_row_bytes(ggml_type, K);

    if (kblock == 32) {
        switch (ggml_type) {
            case 8:  k_unpack_ggml_to_w8<8,  32><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 12: k_unpack_ggml_to_w8<12, 32><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 13: k_unpack_ggml_to_w8<13, 32><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 14: k_unpack_ggml_to_w8<14, 32><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 23: k_unpack_ggml_to_w8<23, 32><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            default: break;
        }
    } else if (kblock == 64) {
        switch (ggml_type) {
            case 8:  k_unpack_ggml_to_w8<8,  64><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 12: k_unpack_ggml_to_w8<12, 64><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 13: k_unpack_ggml_to_w8<13, 64><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 14: k_unpack_ggml_to_w8<14, 64><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 23: k_unpack_ggml_to_w8<23, 64><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            default: break;
        }
    } else if (kblock == 128) {
        switch (ggml_type) {
            case 8:  k_unpack_ggml_to_w8<8,  128><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 12: k_unpack_ggml_to_w8<12, 128><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 13: k_unpack_ggml_to_w8<13, 128><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 14: k_unpack_ggml_to_w8<14, 128><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 23: k_unpack_ggml_to_w8<23, 128><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            default: break;
        }
    } else {
        switch (ggml_type) {
            case 8:  k_unpack_ggml_to_w8<8,  256><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 12: k_unpack_ggml_to_w8<12, 256><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 13: k_unpack_ggml_to_w8<13, 256><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 14: k_unpack_ggml_to_w8<14, 256><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            case 23: k_unpack_ggml_to_w8<23, 256><<<grid, block, 0, st>>>(wb, rb, W_i8, W_d, N, K, ldk); return true;
            default: break;
        }
    }
    if (rdna2_sdot4_dense_supported(ggml_type) && tmp_f16 != nullptr && tmp_f16_elems >= N * K) {
        dequant_f16(ggml_type, W_blocks, 0, N, K, tmp_f16, stream);
        return rdna2_quant_f16_to_w8(tmp_f16, W_i8, W_d, N, K, kblock, stream, ldk);
    }
    return false;
}

bool rdna2_quant_f16_to_w8(const uint16_t* X_f16, int8_t* X_i8, float* X_d,
                           int64_t T, int64_t K, int kblock, void* stream, int64_t ldk) {
    if (!valid_kblock(kblock) || T <= 0 || K <= 0 || (K % kblock) != 0) return false;
    if (ldk <= 0) ldk = K;
    if (ldk < K) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const int64_t total_kb = T * (K / kblock);
    const dim3 grid(static_cast<unsigned>((total_kb + 7) / 8));
    const dim3 block(256);
    if (kblock == 32) {
        k_quant_f16_to_w8<32><<<grid, block, 0, st>>>(X_f16, X_i8, X_d, T, K, ldk);
    } else if (kblock == 64) {
        k_quant_f16_to_w8<64><<<grid, block, 0, st>>>(X_f16, X_i8, X_d, T, K, ldk);
    } else if (kblock == 128) {
        k_quant_f16_to_w8<128><<<grid, block, 0, st>>>(X_f16, X_i8, X_d, T, K, ldk);
    } else {
        k_quant_f16_to_w8<256><<<grid, block, 0, st>>>(X_f16, X_i8, X_d, T, K, ldk);
    }
    return true;
}

bool rdna2_launch_w8_sdot4_gemm(const int8_t* W_i8, const float* W_d,
                                const int8_t* X_i8, const float* X_d,
                                float* Y_f32, int64_t K, int64_t N, int64_t T, int64_t ldy,
                                int kblock, void* stream, int64_t ldk, int tile_mode) {
    const int slot = kb_slot(kblock);
    if (slot < 0 || K <= 0 || N <= 0 || T <= 0 || (K % kblock) != 0) return false;
    if (ldk <= 0) ldk = K;
    if (ldk < K || (ldk & 7) != 0) return false;
    if ((((uintptr_t)W_i8) & 7) != 0 || (((uintptr_t)X_i8) & 7) != 0) return false;
    if (ldy <= 0) ldy = N;
    DeviceMods* dm = get_device_mods();
    if (!dm) return false;
    const int eff_mode = (tile_mode >= 0) ? tile_mode : configured_tile_mode();
    const bool aligned16 = ((ldk & 15) == 0) && ((((uintptr_t)W_i8 | (uintptr_t)X_i8) & 15) == 0);
    const bool can_64t = (dm->fn64t[slot] != nullptr) && aligned16;
    const bool use_64t = can_64t && (eff_mode == 1 || (eff_mode < 0 && (T < 512 || N < 4096)));
    hipFunction_t fn = use_64t ? dm->fn64t[slot] : dm->fn128[slot];
    if (!fn) return false;
    const unsigned bn = use_64t ? 64u : 128u;
    const unsigned threads = use_64t ? 128u : 256u;
    struct __attribute__((packed)) Args {
        const void* w_i8;
        const void* w_d;
        const void* x_i8;
        const void* x_d;
        float* y;
        int k;
        int n;
        int t;
        int ldy;
        int ldk;
    } args{W_i8, W_d, X_i8, X_d, Y_f32, (int)K, (int)N, (int)T, (int)ldy, (int)ldk};
    size_t arg_sz = sizeof(args);
    void* cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,    &arg_sz,
        HIP_LAUNCH_PARAM_END
    };
    const hipError_t e = hipModuleLaunchKernel(
        fn,
        static_cast<unsigned>((N + 127) / 128),
        static_cast<unsigned>((T + bn - 1) / bn),
        1,
        threads, 1, 1,
        0, static_cast<hipStream_t>(stream), nullptr, cfg);
    return e == hipSuccess;
}

bool rdna2_sdot4_dense_gemm(int ggml_type, const uint16_t* X_f16, const void* W_blocks,
                            float* Y_f32, int64_t T, int64_t N, int64_t K, int64_t ldy,
                            void* w8_scratch, size_t w8_scratch_bytes,
                            void*& xq_buf, size_t& xq_buf_bytes,
                            int kblock, void* stream, int tile_mode) {
    if (!valid_kblock(kblock) || !rdna2_sdot4_dense_supported(ggml_type)) return false;
    if (T <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    if ((((uintptr_t)w8_scratch) & 7) != 0) return false;

    const bool direct = rdna2_sdot4_dense_direct(ggml_type);
    const int64_t ldk = rdna2_w8_padded_ldk(K);
    const size_t wi8_bytes = align_up((size_t)N * (size_t)ldk, 256);
    const size_t wd_bytes  = align_up((size_t)N * (size_t)(K / kblock) * sizeof(float), 256);
    const size_t xi8_bytes = align_up((size_t)T * (size_t)ldk, 256);
    const size_t xd_bytes  = align_up((size_t)T * (size_t)(K / kblock) * sizeof(float), 256);

    if (direct) {
        if (wi8_bytes + wd_bytes > w8_scratch_bytes) return false;
    } else {
        if ((size_t)N * (size_t)K * 2 > w8_scratch_bytes) return false;
    }

    const size_t need_xq = direct ? (xi8_bytes + xd_bytes)
                                  : (xi8_bytes + xd_bytes + wi8_bytes + wd_bytes);
    if (xq_buf_bytes < need_xq) {
        if (xq_buf) (void)hipFree(xq_buf);
        xq_buf = nullptr;
        xq_buf_bytes = 0;
        const size_t alloc_sz = align_up(need_xq, 1u << 20);
        if (hipMalloc(&xq_buf, alloc_sz) != hipSuccess) return false;
        xq_buf_bytes = alloc_sz;
    }

    int8_t* x_i8 = static_cast<int8_t*>(xq_buf);
    float*  x_d  = reinterpret_cast<float*>(x_i8 + xi8_bytes);
    int8_t* w_i8 = nullptr;
    float*  w_d  = nullptr;

    if (direct) {
        w_i8 = static_cast<int8_t*>(w8_scratch);
        w_d  = reinterpret_cast<float*>(w_i8 + wi8_bytes);
        if (!rdna2_unpack_ggml_to_w8(ggml_type, W_blocks, w_i8, w_d, N, K, kblock, stream, ldk)) return false;
    } else {
        auto* tmp_f16 = static_cast<uint16_t*>(w8_scratch);
        w_i8 = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(xq_buf) + xi8_bytes + xd_bytes);
        w_d  = reinterpret_cast<float*>(w_i8 + wi8_bytes);
        dequant_f16(ggml_type, W_blocks, 0, N, K, tmp_f16, stream);
        if (!rdna2_quant_f16_to_w8(tmp_f16, w_i8, w_d, N, K, kblock, stream, ldk)) return false;
    }
    if (!rdna2_quant_f16_to_w8(X_f16, x_i8, x_d, T, K, kblock, stream, ldk)) return false;
    return rdna2_launch_w8_sdot4_gemm(w_i8, w_d, x_i8, x_d, Y_f32, K, N, T, ldy, kblock, stream, ldk, tile_mode);
}

}  // namespace strata::kernels
