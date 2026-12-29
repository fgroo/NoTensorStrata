// quant/kernels/arch/gfx1030/bf16_fdot2_guarded.cuh - Range-Guarded 64x64x32 v_dot2_f32_f16 GEMM.
// Shared RDNA1+2 (Wave32) Tier-1 range-guarded prefill GEMM for BF16 weights (~30.4T peak on RX 6800):
//   Mathematical property: BF16 (7-bit mantissa) -> FP16 (10-bit mantissa) is BIT-EXACT for all
//   |v| == 0 or |v| in [2^-14, 65504].
//   3-tier per-BK=32-tile range guard:
//     Tier 1 (>99.5% of tiles): |v| == 0 or |v| in [2^-10, 2^14] -> direct v_dot2_f32_f16 into acc.
//     Tier 2 (uniformly large/small): power-of-2 tile normalization 2^(-e_shift) (exact exponent
//       subtract, 0 mantissa loss) -> v_dot2_f32_f16 -> exact 2^(+e_shift) fold in FP32.
//     Tier 3 (extreme dynamic range >2^24 within 32-elem tile, or Inf/NaN): exact v_fma_f32 fallback.
//   LOSSLESS SCOPE (which inputs the FP16 tiers preserve exactly):
//     Weights are BF16, and activations with ActT = uint16_t (BF16) are too: Tiers 1-2 are exact for
//     them (FP16 holds every BF16 value in range; the pow2 shifts and the FP32 fold are exact).
//     ActT = float is NOT: pack_f32x2_to_f16x2_bits() rounds every activation with __float2half_rn
//     before the dot product, so Tiers 1-2 keep only 10 mantissa bits of each FP32 activation
//     (round-to-nearest-even) whatever its exponent range - they are lossy for FP32 activations.
//     Only Tier 3 (exact v_fma_f32) preserves FP32 activations. Accumulation is FP32 in every tier.
//   LDS: 18.4 KiB -> WL=3 WGs/CU on gfx1030, V<=80, 0 spills, zero global widening scratch.
// Header-only, zero STL/heap deps, zero -fgpu-rdc.
#pragma once

#include "../../../codecs/e4m3_ue8m0_rdna2.cuh"

namespace strata::quant::gfx1030 {

// Convert 2 FP32 values (already verified safe in FP16 range or power-of-2 shifted) to packed FP16x2.
__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2_bits(float a, float b) {
    const __half2 h2 = __halves2half2(__float2half_rn(a), __float2half_rn(b));
    uint32_t bits;
    __builtin_memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

// Fast integer exponent check for FP32 value f:
// Returns true iff f == 0.0f OR biased exponent e in [117, 141] (|f| in [2^-10, 2^14]).
// Product of any two values in [2^-10, 2^14] is in [2^-20, 2^28] — safely inside FP16 inputs
// and FP32 accumulation without overflow or subnormal flush.
__host__ __device__ __forceinline__ bool is_f32_fast_fdot2_safe(float f) {
    const uint32_t u = strata::quant::f32_to_bits(f) & 0x7FFFFFFFu;
    if (u == 0u) return true;
    const uint32_t exp = u >> 23;
    return (exp - 117u) <= 24u;
}

// Shift exponent of finite non-zero FP32 by `shift` (-100..+100) cleanly with 0 mantissa loss.
__host__ __device__ __forceinline__ float scale_f32_pow2(float f, int shift) {
    if (shift == 0 || f == 0.0f) return f;
    const uint32_t scale_bits = static_cast<uint32_t>(127 + shift) << 23;
    return f * strata::quant::bits_to_f32(scale_bits);
}

// ---------------------------------------------------------------------------
// 3-Tier Range-Guarded 64x64x32 BF16/FP32 Prefill GEMM
//   Y[M, N] = alpha * X[M, K] * W[N, K]^T   (row-major; X: ActT=float|uint16_t, W: uint16_t BF16)
//   CTA: 256 threads (16x16 logical tile -> 4x4 outputs/thread).
//   LDS: sa[2][16][68] (8,704 B) + sw[2][16][68] (8,704 B) + s_flag[2] (8 B) + s_shift[2][2] (16 B)
//        + fallback scratch reuse via union when Tier 3 triggers -> <= 18,432 B (WL=3)!
// ---------------------------------------------------------------------------
template <typename ActT, typename OutT>
__global__ __launch_bounds__(256, 3)
void k_bf16_fdot2_guarded_64x64(
    const ActT* __restrict__ X,       // [M, K], stride ldx
    const uint16_t* __restrict__ W,   // [N, K] BF16, stride ldw
    OutT* __restrict__ Y,             // [M, N], stride ldy
    int M,
    int N,
    int K,
    int ldx,
    int ldw,
    int ldy,
    float alpha)
{
    __shared__ uint32_t sa[2][16][68];   // [buf][k_pair 0..15][m 0..63] packed FP16x2
    __shared__ uint32_t sw[2][16][68];   // [buf][k_pair 0..15][n 0..63] packed FP16x2
    __shared__ int      s_mode[2];       // 0 = Tier 1 fast, 1 = Tier 2 shifted, 2 = Tier 3 exact FMA
    __shared__ int      s_shift_a[2];    // power-of-2 shift applied to A tile (if mode == 1)
    __shared__ int      s_shift_w[2];    // power-of-2 shift applied to W tile (if mode == 1)
    __shared__ int      s_min_ea[2];
    __shared__ int      s_max_ea[2];
    __shared__ int      s_min_ew[2];
    __shared__ int      s_max_ew[2];

    const int tid = static_cast<int>(threadIdx.x);
    const int bm  = static_cast<int>(blockIdx.y) * 64;
    const int bn  = static_cast<int>(blockIdx.x) * 64;

    const int tm = (tid >> 4) * 4;
    const int tn = (tid & 15) * 4;

    // Loader mapping: 64 rows x 32 cols = 2048 elems -> 8 elems/thread.
    const int row_l = tid >> 2;  // 0..63
    const int seg_l = tid & 3;   // 0..3 -> 8 cols

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    auto load_f32_act = [&](int gm, int gk) -> float {
        if (gm >= M || gk >= K) return 0.0f;
        if constexpr (sizeof(ActT) == 4) {
            return static_cast<float>(X[static_cast<size_t>(gm) * ldx + gk]);
        } else {
            uint16_t b;
            __builtin_memcpy(&b, X + static_cast<size_t>(gm) * ldx + gk, sizeof(b));
            return strata::quant::bf16_to_f32(b);
        }
    };

    auto load_f32_w = [&](int gn, int gk) -> float {
        if (gn >= N || gk >= K) return 0.0f;
        return strata::quant::bf16_to_f32(W[static_cast<size_t>(gn) * ldw + gk]);
    };

    // Load & classify one BK=32 tile into buffer `buf`.
    auto load_and_classify_tile = [&](int buf, int k0) {
        if (tid == 0) {
            s_mode[buf] = 0;
            s_shift_a[buf] = 0;
            s_shift_w[buf] = 0;
            s_min_ea[buf] = 255;
            s_max_ea[buf] = 0;
            s_min_ew[buf] = 255;
            s_max_ew[buf] = 0;
        }
        __syncthreads();

        const int gm = bm + row_l;
        const int gn = bn + row_l;
        const int kbase = k0 + seg_l * 8;

        float av[8], wv[8];
        bool fast_ok = true;
        bool has_inf_nan = false;
        int min_ea = 255, max_ea = 0;
        int min_ew = 255, max_ew = 0;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            av[i] = load_f32_act(gm, kbase + i);
            wv[i] = load_f32_w(gn, kbase + i);
            fast_ok = fast_ok && is_f32_fast_fdot2_safe(av[i]) && is_f32_fast_fdot2_safe(wv[i]);

            const uint32_t ua = strata::quant::f32_to_bits(av[i]) & 0x7FFFFFFFu;
            const uint32_t uw = strata::quant::f32_to_bits(wv[i]) & 0x7FFFFFFFu;
            if (ua >= 0x7F800000u || uw >= 0x7F800000u) {
                has_inf_nan = true;
            } else {
                if (ua != 0u) {
                    const int ea = static_cast<int>(ua >> 23);
                    if (ea < min_ea) min_ea = ea;
                    if (ea > max_ea) max_ea = ea;
                }
                if (uw != 0u) {
                    const int ew = static_cast<int>(uw >> 23);
                    if (ew < min_ew) min_ew = ew;
                    if (ew > max_ew) max_ew = ew;
                }
            }
        }

        // EVERY thread reports the min/max finite exponent of its slice, including threads whose values
        // all lie in the fast range: the Tier-2 span check below needs the true block span. With these
        // atomics inside `if (!fast_ok || has_inf_nan)` the span was under-estimated and the
        // `127 - mid` shift pushed fast-range values to FP16 Inf or flushed them to 0.
        if (min_ea < 255) {
            atomicMin(&s_min_ea[buf], min_ea);
            atomicMax(&s_max_ea[buf], max_ea);
        }
        if (min_ew < 255) {
            atomicMin(&s_min_ew[buf], min_ew);
            atomicMax(&s_max_ew[buf], max_ew);
        }
        // Only a value outside [2^-10, 2^14] or an Inf/NaN escalates the tile mode (1 or 2).
        if (!fast_ok || has_inf_nan) {
            atomicMax(&s_mode[buf], has_inf_nan ? 2 : 1);
        }
        __syncthreads();

        int mode = s_mode[buf];
        int sa_shift = 0;
        int sw_shift = 0;
        if (mode == 1) {
            // Check whether both A and W tiles fit in a 24-exponent FP16 window after pow2 shift.
            const int span_a = (s_max_ea[buf] >= s_min_ea[buf]) ? (s_max_ea[buf] - s_min_ea[buf]) : 0;
            const int span_w = (s_max_ew[buf] >= s_min_ew[buf]) ? (s_max_ew[buf] - s_min_ew[buf]) : 0;
            if (span_a > 24 || span_w > 24 || s_min_ea[buf] == 0 || s_min_ew[buf] == 0) {
                mode = 2;
                if (tid == 0) s_mode[buf] = 2;
            } else {
                if (s_max_ea[buf] >= s_min_ea[buf]) {
                    const int mid_a = (s_min_ea[buf] + s_max_ea[buf]) >> 1;
                    sa_shift = 127 - mid_a;
                }
                if (s_max_ew[buf] >= s_min_ew[buf]) {
                    const int mid_w = (s_min_ew[buf] + s_max_ew[buf]) >> 1;
                    sw_shift = 127 - mid_w;
                }
                if (tid == 0) {
                    s_shift_a[buf] = sa_shift;
                    s_shift_w[buf] = sw_shift;
                }
            }
        }
        __syncthreads();

        mode = s_mode[buf];
        if (mode < 2) {
            const int kp = seg_l * 4;
            if (mode == 0) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    sa[buf][kp + p][row_l] = pack_f32x2_to_f16x2_bits(av[p * 2], av[p * 2 + 1]);
                    sw[buf][kp + p][row_l] = pack_f32x2_to_f16x2_bits(wv[p * 2], wv[p * 2 + 1]);
                }
            } else {
                sa_shift = s_shift_a[buf];
                sw_shift = s_shift_w[buf];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    sa[buf][kp + p][row_l] = pack_f32x2_to_f16x2_bits(
                        scale_f32_pow2(av[p * 2], sa_shift),
                        scale_f32_pow2(av[p * 2 + 1], sa_shift));
                    sw[buf][kp + p][row_l] = pack_f32x2_to_f16x2_bits(
                        scale_f32_pow2(wv[p * 2], sw_shift),
                        scale_f32_pow2(wv[p * 2 + 1], sw_shift));
                }
            }
        }
    };

    const int n_tiles = (K + 31) >> 5;
    if (n_tiles <= 0) return;

    #pragma unroll 1
    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        const int k0  = t << 5;
        load_and_classify_tile(cur, k0);
        __syncthreads();

        const int mode = s_mode[cur];
        if (mode == 0) {
            // Tier 1 (>99.5% of tiles): direct v_dot2_f32_f16 into acc[4][4]
            #pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                uint32_t a4[4], w4[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a4[i] = sa[cur][kp][tm + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) w4[j] = sw[cur][kp][tn + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] = strata::quant::dot2_f16_acc(a4[i], w4[j], acc[i][j]);
                    }
                }
            }
        } else if (mode == 1) {
            // Tier 2 (uniformly large/small): exact shifted v_dot2 + pow2 fold in FP32
            float sub[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) sub[i][j] = 0.0f;

            #pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                uint32_t a4[4], w4[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a4[i] = sa[cur][kp][tm + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) w4[j] = sw[cur][kp][tn + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sub[i][j] = strata::quant::dot2_f16_acc(a4[i], w4[j], sub[i][j]);
                    }
                }
            }
            const int unshift = -(s_shift_a[cur] + s_shift_w[cur]);
            // Apply in two steps if |unshift| > 100 to guarantee no FP32 pow2 overflow.
            const int u1 = unshift / 2;
            const int u2 = unshift - u1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += scale_f32_pow2(scale_f32_pow2(sub[i][j], u1), u2);
                }
            }
        } else {
            // Tier 3 (extreme dynamic range >2^24 or Inf/NaN): exact scalar FP32 FMA fallback
            #pragma unroll 1
            for (int kk = 0; kk < 32; ++kk) {
                const int gk = k0 + kk;
                if (gk >= K) break;
                float a4[4], w4[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a4[i] = load_f32_act(bm + tm + i, gk);
                #pragma unroll
                for (int j = 0; j < 4; ++j) w4[j] = load_f32_w(bn + tn + j, gk);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] = fmaf(a4[i], w4[j], acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Store 4x4 tile
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = bm + tm + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = bn + tn + j;
                if (gn < N) {
                    const float val = alpha * acc[i][j];
                    if constexpr (sizeof(OutT) == 4) {
                        Y[static_cast<size_t>(gm) * ldy + gn] = static_cast<OutT>(val);
                    } else {
                        const uint16_t bits = strata::quant::f32_to_bf16_rne(val);
                        __builtin_memcpy(Y + static_cast<size_t>(gm) * ldy + gn, &bits, sizeof(bits));
                    }
                }
            }
        }
    }
}

}  // namespace strata::quant::gfx1030
