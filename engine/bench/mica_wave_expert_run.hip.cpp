// wave_expert_run.hip — Mica WaveExpertRun: wave-wide deduplicating expert dispatch
// Target: gfx1030 (RX 6800), wave32, NO WMMA. Standalone test scaffold — no engine code.
//
// What this proves (goal mxudjhma-aqk0sj):
//   1. A physical loop layer's 3 diagonal lanes (top-8 experts each) are deduplicated
//      into a unique expert list with per-lane P0/P1 plane masks.
//   2. Each unique expert's weights are read ONCE per wave and multiplied against
//      every masked lane (lanes batched inside one kernel, weights loaded per row).
//   3. Q2_0-class 2-bit weights are unpacked in registers to int8 and dotted with
//      int8 activations via __builtin_amdgcn_sdot4 (v_dot4c_i32_i8 on RDNA2).
//   4. Counters measure achieved dedup factor and effective bandwidth.
//
// DOCUMENTED ASSUMPTIONS:
//   - Test geometry: expert = [N=512 rows][K=512 cols] (one 512-weight superblock/row).
//   - Q2_0-class level mapping: code c in {0..3} -> level c-1 in {-1,0,1,2}
//     (ggml dequantize_row_q2_0 uses q-1; verify against pinned ggml-quants.c
//     before production use).
//   - P1 refinement plane: second 2-bit plane; P0+P1 combined level = (c0<<2|c1)-8
//     in [-8,7]. P0-only levels are NOT the midpoint of that grid — the plane-mask
//     MECHANISM is under test here, not quantizer optimality.
//   - Scale granularity: 8 fp16 scales per row (one per 64-weight subblock), as Q2_0.
//     Lane l owns columns [16l,16l+16), entirely inside subblock l/4, so per-lane
//     partials scale by one d and the 32-lane butterfly reduce is per-subblock exact.
//   - fp16 handled with an identical manual decoder/encoder on host and device.
//   - int4 dots on this silicon (corrected 12-20): only the COMPACT v_dot8c_i32_i4 is gfx11-only
//     (dot3-insts). The signed VOP3P v_dot8_i32_i4 (__builtin_amdgcn_sdot8, dot1-insts) and the
//     unsigned v_dot8_u32_u4 (udot8, dot7-insts) ARE native on gfx103x and on RDNA 1.1/1.2
//     (gfx1011/1012); Navi 10 (gfx1010) has no dot products. A signed 4-bit weight path (one
//     sdot8 per 8 levels; int8 activations via nibble split + bias) is a phase-2 option; this
//     scaffold uses the verified v_dot4c_i32_i8 path, which is the best int8 dot on every one
//     of those chips (the engine's dp4a.hpp dispatches exactly that).
//   - Plane masks are PER LANE: lanes in p1_mask get P0+P1 levels, masked lanes outside
//     p1_mask get P0-only levels (both from the same P0 read; the P1 word is read once per
//     expert row). Verified by phases 1b (mixed plan) and 1c (P0-only) — review 2026-12-20.
//   - Integer-probe exactness bound: worst-case |sum| < 2^24, so float sums of
//     exact integers stay exact regardless of atomic/reduction order.
//
// Build (in-tree): cmake target mica_wave_expert_run (EXCLUDE_FROM_ALL, STRATA_ENABLE_HIP);
// standalone: hipcc -O2 --offload-arch=gfx1030 wave_expert_run.hip -o wave_expert_run
// Run:   mica_wave_expert_run  (or ./wave_expert_run) — phases 0-4: primitives, int-exact, mixed/P0-only
//                                      plane plans, scaled checks, perf, bw-probe)

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include <algorithm>

// ---------------------------------------------------------------- constants
static constexpr int NUM_EXPERTS = 256;
static constexpr int TOP_K       = 8;
static constexpr int LANES       = 3;      // diagonal wave: p=0 draft, p=1 refine, p=2 verify
static constexpr int EXP_N       = 512;    // output rows per test expert
static constexpr int EXP_K       = 512;    // input cols (one superblock per row)
static constexpr int SUB         = 64;     // scale subblock
static constexpr int SCALES_PER_ROW   = EXP_K / SUB;         // 8
static constexpr int CODE_BYTES_ROW   = EXP_K / 4;           // 128 B (2-bit codes)
static constexpr int SCALE_BYTES_ROW  = SCALES_PER_ROW * 2;  // 16 B fp16
static constexpr int ROW_BYTES_P0     = CODE_BYTES_ROW + SCALE_BYTES_ROW; // 144 B
static constexpr int P1_BYTES_ROW     = CODE_BYTES_ROW;      // 128 B refinement plane
static constexpr int COLS_PER_LANE    = EXP_K / 32;           // 16

static const int64_t EXPERT_P0_STRIDE = (int64_t)EXP_N * ROW_BYTES_P0;
static const int64_t EXPERT_P1_STRIDE = (int64_t)EXP_N * P1_BYTES_ROW;

// Device probes (the MICA_DEBUG prints) are COMPILE-TIME. With them as runtime branches the
// hot loop stayed un-unrolled (~7000 instructions, a single v_dot4c, ~800 basic blocks) and
// codegen was fragile: the per-lane plane fix cost +23% in that build but +2% in the lean
// one, and the lean build is 13-15% faster on its own (idle-GPU A/B, 2026-12-20, RESULTS.md).
// Build with -DMICA_PROBE=1 to enable the prints; MICA_DEBUG=1 then selects them at runtime.
#ifndef MICA_PROBE
#define MICA_PROBE 0
#endif

// ---------------------------------------------------------------- fp16 (host+device identical)
static inline __host__ __device__ float fp16_bits_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign << 31;
        else {                                  // subnormal: man * 2^-24
            float v = (float)man * 0x1p-24f;
            uint32_t vb; memcpy(&vb, &v, 4);
            bits = (sign << 31) | vb;
        }
    } else if (exp == 0x1F) {
        bits = (sign << 31) | 0x7F800000u | (man ? (1u << 22) : 0u);
    } else {
        bits = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
    }
    float f; memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t fp32_to_fp16_bits(float f) {  // truncating; fine for synthetic scales
    uint32_t b; memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const int exp = (int)((b >> 23) & 0xFFu) - 127;
    const uint32_t man = b & 0x7FFFFF;
    if (exp + 15 <= 0)  return (uint16_t)sign;
    if (exp + 15 >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (man >> 13));
}

// ---------------------------------------------------------------- device structs
struct alignas(16) WaveExpertRun {
    uint32_t expert_id;   // 0..NUM_EXPERTS-1
    uint8_t  lane_mask;   // bit l: lane l hit this expert (P0 bytes)
    uint8_t  p1_mask;     // subset of lane_mask needing the P1 refinement plane
    uint8_t  pad[2];
};

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ int sdot4(int acc, unsigned a, unsigned b) {
    // v_dot4c_i32_i8 — present on RDNA2 (gfx1030). Inline asm keeps the exact
    // instruction; the builtin's arg list varies across clang versions.
    asm volatile("v_dot4c_i32_i8 %0, %1, %2" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}

// Unpack 4 packed bytes (16 x 2-bit codes, LSB-first per byte) into 4 int8x4 words.
__device__ __forceinline__ void unpack_codes(
        uint32_t wword, uint32_t p1word, bool has_p1, int out_words[4]) {
    for (int j = 0; j < 4; ++j) {
        unsigned packed = 0;
        for (int b = 0; b < 4; ++b) {
            const int idx = 4 * j + b;
            const int c0 = (int)((wword >> (2 * idx)) & 3u);
            int lvl;
            if (has_p1) {
                const int c1 = (int)((p1word >> (2 * idx)) & 3u);
                lvl = ((c0 << 2) | c1) - 8;                 // [-8, 7]
            } else {
                lvl = c0 - 1;                               // [-1, 2] (Q2_0 mapping)
            }
            // sign-extend to int8, then keep ONLY the low 8 bits before shifting
            packed |= ((uint32_t)(uint8_t)(int8_t)lvl) << (8 * b);
        }
        out_words[j] = (int)packed;
    }
}

// One unique expert x one physical layer: weights read once, all masked lanes served.
// grid = unique experts; block = 32 lanes (wave32).
__global__ void wave_expert_run_kernel(
        const WaveExpertRun* runs, int n_runs,
        const uint8_t* w_pool, const uint8_t* p1_pool,
        const int8_t* acts,            // [LANES][EXP_K] int8 activations
        const float* act_scales,       // [LANES]
        float* out,                    // [LANES][EXP_N] accumulated contributions
        unsigned long long* ctr_unique, unsigned long long* ctr_bytes,
        int probe, int chunks) {
    // chunks=1: one block per unique expert, all rows. chunks>1: each expert's
    // rows split across `chunks` blocks (production row-parallel pattern).
    const int slot = blockIdx.x / chunks;
    if (slot >= n_runs) return;
    const WaveExpertRun r = runs[slot];
    if (r.lane_mask == 0) return;
    const int lane = threadIdx.x;                     // 0..31
    const bool has_p1 = (r.p1_mask != 0);
    const int rows_per = EXP_N / chunks;
    const int row0 = (blockIdx.x % chunks) * rows_per;

    const uint8_t* w_base = w_pool + (int64_t)r.expert_id * EXPERT_P0_STRIDE;
    const uint8_t* p1_base = has_p1 ? (p1_pool + (int64_t)r.expert_id * EXPERT_P1_STRIDE)
                                    : nullptr;

    if (lane == 0) {
        atomicAdd(ctr_unique, 1ULL);
        atomicAdd(ctr_bytes, (unsigned long long)EXP_N *
                    (ROW_BYTES_P0 + (has_p1 ? P1_BYTES_ROW : 0)));
    }

    const int col0 = lane * COLS_PER_LANE;            // this lane's column slice
    const int sub  = col0 / SUB;                      // lane's scale subblock (lane/4)
    const int byte0 = col0 / 4;                       // 4 code bytes per lane

    for (int row = row0; row < row0 + rows_per; ++row) {
        const uint8_t* row_p0 = w_base + (int64_t)row * ROW_BYTES_P0;
        uint32_t wword;  memcpy(&wword, row_p0 + byte0, 4);
        uint16_t hbits;  memcpy(&hbits, row_p0 + CODE_BYTES_ROW + sub * 2, 2);
        const float d = fp16_bits_to_float(hbits);
        uint32_t p1word = 0;
        if (has_p1) {
            const uint8_t* row_p1 = p1_base + (int64_t)row * P1_BYTES_ROW;
            memcpy(&p1word, row_p1 + byte0, 4);
        }
        int w_words[4];
        unpack_codes(wword, p1word, has_p1, w_words);
#if MICA_PROBE
        if (probe && slot == 0 && lane == 0 && row == 0) {
            printf("probe: expert=%u has_p1=%d wword=%08x p1word=%08x "
                   "ww0=%08x ww3=%08x sub=%d\n",
                   r.expert_id, (int)has_p1, wword, p1word, w_words[0], w_words[3], sub);
        }
#else
        (void)probe;
#endif

        // serve every masked lane with these weights (batched across lanes).
        // PER-LANE plane selection (review 2026-12-20, RESULTS.md bug #5): w_words holds the
        // P1-refined set when any lane needs P1 (P0-only otherwise); a masked lane outside
        // p1_mask under a P1 expert gets a P0-only set unpacked here, from the same P0 word
        // (the P1 word is still read once per expert row). Both loops index their arrays with
        // constant j — a per-lane `const int* ww` selector demoted the arrays to scratch
        // (48 B private segment) and cost +23-30% (idle-GPU A/B, 2026-12-20).
        uint32_t lmask = r.lane_mask;
        for (int l = 0; l < LANES; ++l, lmask >>= 1) {
            if (!(lmask & 1u)) continue;
            const bool lane_p1 = ((r.p1_mask >> l) & 1u) != 0;
            const int8_t* arow = acts + (int64_t)l * EXP_K + col0;
            int acc = 0;
            if (has_p1 && !lane_p1) {                     // P0-only lane under a P1 expert
                int w0[4];
                unpack_codes(wword, 0u, false, w0);
                for (int j = 0; j < 4; ++j) {
                    unsigned aw; memcpy(&aw, arow + 4 * j, 4);
                    acc = sdot4(acc, aw, w0[j]);
                }
            } else {
                for (int j = 0; j < 4; ++j) {
                    unsigned aw; memcpy(&aw, arow + 4 * j, 4);
#if MICA_PROBE
                    if (probe && slot == 0 && lane == 0 && row == 0 && l == 0 && j == 0)
                        printf("probe: aw0=%08x\n", aw);
#endif
                    acc = sdot4(acc, aw, w_words[j]);
                }
            }
#if MICA_PROBE
            if (probe && slot == 0 && lane == 0 && row == 0 && l == 0)
                printf("probe: lane0 acc=%d d=%g\n", acc, d);
#endif
            float part = (float)acc * d;              // one subblock scale per lane slice
            for (int off = 16; off >= 1; off >>= 1)   // wave32 butterfly reduce
                part += __shfl_xor(part, off);        // HIP sig: (var, lane_mask, width)
#if MICA_PROBE
            if (probe && slot == 0 && lane == 0 && row == 0 && l == 0)
                printf("probe: part_reduced=%.10g add=%.10g\n",
                       part, part * act_scales[l]);
#endif
            if (lane == 0)
                atomicAdd(&out[l * EXP_N + row], part * act_scales[l]);
        }
    }
}

// Dispatch: per-lane top-k expert lists -> unique WaveExpertRun list with masks.
// Serial test kernel (one thread); production version would be device-parallel.
__global__ void dispatch_kernel(const int* lane_experts,  // [LANES][TOP_K]
                                WaveExpertRun* runs, int* n_runs,
                                const uint8_t* p1_plan)    // [LANES]: lane needs P1?
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t seen[NUM_EXPERTS / 32] = {0};
    int n = 0;
    for (int l = 0; l < LANES; ++l)
        for (int i = 0; i < TOP_K; ++i) {
            const int e = lane_experts[l * TOP_K + i];
            if ((seen[e >> 5] >> (e & 31)) & 1u) continue;
            seen[e >> 5] |= 1u << (e & 31);
            WaveExpertRun r{};
            r.expert_id = (uint32_t)e;
            runs[n++] = r;
        }
    for (int s = 0; s < n; ++s)
        for (int l = 0; l < LANES; ++l)
            for (int i = 0; i < TOP_K; ++i)
                if (lane_experts[l * TOP_K + i] == (int)runs[s].expert_id) {
                    runs[s].lane_mask |= (uint8_t)(1u << l);
                    if (p1_plan && p1_plan[l]) runs[s].p1_mask |= (uint8_t)(1u << l);
                }
    *n_runs = n;
}

// ---------------------------------------------------------------- host side
#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); \
    exit(1); } } while (0)

struct Trace { std::vector<int> lane_experts; };

static Trace make_trace(std::mt19937& rng, double skew, double rho) {
    std::vector<double> pop(NUM_EXPERTS);
    double sum = 0;
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        pop[e] = (skew > 0) ? std::pow(1.0 / (e + 1), skew) : 1.0;
        sum += pop[e];
    }
    for (auto& p : pop) p /= sum;
    std::discrete_distribution<int> dist(pop.begin(), pop.end());
    Trace t;
    t.lane_experts.assign(LANES * TOP_K, 0);
    std::vector<int> prev(TOP_K, -1);
    for (int l = 0; l < LANES; ++l)
        for (int i = 0; i < TOP_K; ++i) {
            if (prev[i] >= 0 && (double)(rng() % 1000) / 1000.0 < rho) {
                t.lane_experts[l * TOP_K + i] = prev[i];
            } else {
                const int e = dist(rng);
                t.lane_experts[l * TOP_K + i] = e;
                prev[i] = e;
            }
        }
    return t;
}

// CPU reference for the unique-expert list (single pass, deterministic order).
static void cpu_reference(const std::vector<WaveExpertRun>& runs,
                          const std::vector<uint8_t>& p0_pool,
                          const std::vector<uint8_t>& p1_pool,
                          const std::vector<int8_t>& acts,
                          const std::vector<float>& act_scales,
                          std::vector<float>& out) {
    for (const auto& r : runs) {
        const uint8_t* wbase = p0_pool.data() + (int64_t)r.expert_id * EXPERT_P0_STRIDE;
        const uint8_t* p1base = p1_pool.data() + (int64_t)r.expert_id * EXPERT_P1_STRIDE;
        for (int l = 0; l < LANES; ++l) {
            if (!(r.lane_mask & (1u << l))) continue;
            const bool has_p1 = (r.p1_mask & (1u << l)) != 0;
            for (int row = 0; row < EXP_N; ++row) {
                const uint8_t* rowp = wbase + (int64_t)row * ROW_BYTES_P0;
                double acc = 0;
                for (int s = 0; s < SCALES_PER_ROW; ++s) {
                    uint16_t hb; memcpy(&hb, rowp + CODE_BYTES_ROW + s * 2, 2);
                    const float d = fp16_bits_to_float(hb);
                    double part = 0;
                    for (int k = s * SUB; k < (s + 1) * SUB; ++k) {
                        const int c0 = (rowp[k / 4] >> (2 * (k % 4))) & 3u;
                        int lvl;
                        if (has_p1) {
                            const int c1 = (p1base[(int64_t)row * P1_BYTES_ROW + k / 4]
                                            >> (2 * (k % 4))) & 3u;
                            lvl = ((c0 << 2) | c1) - 8;
                        } else {
                            lvl = (int)c0 - 1;
                        }
                        part += (double)lvl * (double)acts[(int64_t)l * EXP_K + k];
                    }
                    acc += (double)part * (double)d;
                }
                out[(int64_t)l * EXP_N + row] += (float)(acc * (double)act_scales[l]);
            }
        }
    }
}

// Isolated sdot4 semantics check: sdot4(0, [1,2,3,4], [1,1,1,1]) must be 10.
__global__ void sdot4_probe(int* result) {
    unsigned a = 0x04030201u;                 // bytes 1,2,3,4 (LE)
    unsigned b = 0x01010101u;
    result[0] = sdot4(0, a, b);
}

// Isolated butterfly check: part = lane id, full 32-lane xor butterfly must sum
// to 0+1+...+31 = 496 in every lane.
__global__ void shfl_probe(float* result) {
    float part = (float)threadIdx.x;
    for (int off = 16; off >= 1; off >>= 1)
        part += __shfl_xor(part, off);
    result[threadIdx.x] = part;
}

// ---------------------------------------------------------------- main
int main() {
    int failures = 0;
    std::mt19937 rng(42);

    // ---- phase 0b: butterfly primitive ----
    {
        float* d_res; HIP_CHECK(hipMalloc(&d_res, 32 * sizeof(float)));
        shfl_probe<<<1, 32>>>(d_res);
        float h[32];
        HIP_CHECK(hipMemcpy(h, d_res, sizeof(h), hipMemcpyDeviceToHost));
        bool ok = true;
        for (int i = 0; i < 32; ++i) if (h[i] != 496.0f) ok = false;
        printf("[phase0b shfl   ] butterfly sum = %.0f (expect 496) -> %s\n",
               h[0], ok ? "PASS" : "FAIL");
        if (!ok) failures++;
        HIP_CHECK(hipFree(d_res));
    }

    // ---- phase 0: sdot4 instruction semantics ----
    {
        int* d_res; HIP_CHECK(hipMalloc(&d_res, sizeof(int)));
        sdot4_probe<<<1, 1>>>(d_res);
        int h_res = -1;
        HIP_CHECK(hipMemcpy(&h_res, d_res, sizeof(int), hipMemcpyDeviceToHost));
        const bool ok = (h_res == 10);
        printf("[phase0 sdot4   ] sdot4(0,[1,2,3,4],[1,1,1,1]) = %d -> %s\n",
               h_res, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
        HIP_CHECK(hipFree(d_res));
    }

    // ---- weight pools (footprint ~23 MB; far under the 1 GB goal bound) ----
    std::vector<uint8_t> p0_pool((size_t)NUM_EXPERTS * EXPERT_P0_STRIDE);
    std::vector<uint8_t> p1_pool((size_t)NUM_EXPERTS * EXPERT_P1_STRIDE);
    {
        std::uniform_int_distribution<int> code(0, 3);
        for (auto& b : p0_pool)
            b = (uint8_t)((code(rng) << 6) | (code(rng) << 4) | (code(rng) << 2) | code(rng));
        for (auto& b : p1_pool)
            b = (uint8_t)((code(rng) << 6) | (code(rng) << 4) | (code(rng) << 2) | code(rng));
    }
    auto fill_scales = [&](std::vector<uint8_t>& pool, float lo, float hi, bool uniform_one) {
        std::uniform_real_distribution<float> ds(lo, hi);
        for (int e = 0; e < NUM_EXPERTS; ++e)
            for (int row = 0; row < EXP_N; ++row)
                for (int s = 0; s < SCALES_PER_ROW; ++s) {
                    const float d = uniform_one ? 1.0f : ds(rng);
                    const uint16_t h = fp32_to_fp16_bits(d);
                    uint8_t* dst = pool.data() + (int64_t)e * EXPERT_P0_STRIDE +
                                  (int64_t)row * ROW_BYTES_P0 + CODE_BYTES_ROW + s * 2;
                    memcpy(dst, &h, 2);
                }
    };

    uint8_t *d_p0, *d_p1;
    HIP_CHECK(hipMalloc(&d_p0, p0_pool.size()));
    HIP_CHECK(hipMalloc(&d_p1, p1_pool.size()));
    HIP_CHECK(hipMemcpy(d_p1, p1_pool.data(), p1_pool.size(), hipMemcpyHostToDevice));

    // ---- one wave run: dispatch + kernel + reference; returns measured stats ----
    bool probe_warned = false;
    struct Stats { int unique; double dedup; double bw_gbps; std::vector<float> out_dev;
                   size_t mism; double max_rel; double max_abs; int shared; };
    // p1_lanes: 0 = no lane pulls P1 (P0-only), 1 = all lanes pull P1, 2 = MIXED plan
    // [0,1,1] (draft lane P0-only, refine+verify P1 — the production case).
    auto real_run = [&](const Trace& t, int p1_lanes, int reps, bool unit_scales) -> Stats {
        std::vector<int8_t> acts((size_t)LANES * EXP_K);
        std::vector<float> act_scales(LANES, unit_scales ? 1.0f : 0.01f);
        if (!unit_scales)
            for (int l = 0; l < LANES; ++l) act_scales[l] = 0.01f * (float)(l + 1);
        std::uniform_int_distribution<int> ai(-127, 127);
        for (auto& a : acts) a = (int8_t)ai(rng);

        std::vector<uint8_t> p1_plan(LANES, p1_lanes == 1 ? 1 : 0);
        if (p1_lanes == 2) { p1_plan[0] = 0; p1_plan[1] = 1; p1_plan[2] = 1; }
        uint8_t* d_plan; HIP_CHECK(hipMalloc(&d_plan, LANES));
        HIP_CHECK(hipMemcpy(d_plan, p1_plan.data(), LANES, hipMemcpyHostToDevice));

        int* d_le; WaveExpertRun* d_runs; int* d_n; unsigned long long* d_ctr;
        HIP_CHECK(hipMalloc(&d_le,  LANES * TOP_K * sizeof(int)));
        HIP_CHECK(hipMalloc(&d_runs, LANES * TOP_K * sizeof(WaveExpertRun)));
        HIP_CHECK(hipMalloc(&d_n,   sizeof(int)));
        HIP_CHECK(hipMalloc(&d_ctr, 2 * sizeof(unsigned long long)));
        HIP_CHECK(hipMemcpy(d_le, t.lane_experts.data(), LANES * TOP_K * sizeof(int),
                            hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_ctr, 0, 2 * sizeof(unsigned long long)));
        dispatch_kernel<<<1, 32>>>(d_le, d_runs, d_n, d_plan);

        int h_n = 0;
        HIP_CHECK(hipMemcpy(&h_n, d_n, sizeof(int), hipMemcpyDeviceToHost));
        if (getenv("MICA_DEBUG")) {
            std::vector<WaveExpertRun> dbg(LANES * TOP_K);
            HIP_CHECK(hipMemcpy(dbg.data(), d_runs, LANES * TOP_K * sizeof(WaveExpertRun),
                                hipMemcpyDeviceToHost));
            for (int i = 0; i < std::min(h_n > 0 ? h_n : 0, LANES * TOP_K); ++i)
                fprintf(stderr, "dbg run[%d]: id=%u mask=%02x p1=%02x\n", i,
                        dbg[i].expert_id, dbg[i].lane_mask, dbg[i].p1_mask);
            fprintf(stderr, "dbg h_n=%d\n", h_n);
        }
        std::vector<WaveExpertRun> runs(LANES * TOP_K);
        HIP_CHECK(hipMemcpy(runs.data(), d_runs, h_n * sizeof(WaveExpertRun),
                            hipMemcpyDeviceToHost));

        int8_t* d_acts; float* d_as; float* d_out;
        HIP_CHECK(hipMalloc(&d_acts, acts.size()));
        HIP_CHECK(hipMemcpy(d_acts, acts.data(), acts.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_as, act_scales.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_as, act_scales.data(), act_scales.size() * sizeof(float),
                            hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_out, (size_t)LANES * EXP_N * sizeof(float)));
        HIP_CHECK(hipMemset(d_out, 0, (size_t)LANES * EXP_N * sizeof(float)));

        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
        const int probe = getenv("MICA_DEBUG") ? 1 : 0;
        if (probe && !MICA_PROBE && !probe_warned) {
            fprintf(stderr, "MICA_DEBUG=1 ignored: device probes need a -DMICA_PROBE=1 build\n");
            probe_warned = true;
        }
        const bool no_kernel = getenv("MICA_NOKERNEL") != nullptr;
        HIP_CHECK(hipEventRecord(e0));
        for (int i = 0; i < (no_kernel ? 0 : reps); ++i)
            wave_expert_run_kernel<<<h_n, 32>>>(d_runs, h_n, d_p0, d_p1,
                                               d_acts, d_as, d_out, d_ctr, d_ctr + 1,
                                               probe, 1);
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));

        Stats st;
        st.mism = 0; st.max_rel = 0; st.max_abs = 0;
        st.shared = 0;
        st.out_dev.assign((size_t)LANES * EXP_N, 0.0f);
        HIP_CHECK(hipMemcpy(st.out_dev.data(), d_out, st.out_dev.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
        unsigned long long ctr[2];
        HIP_CHECK(hipMemcpy(ctr, d_ctr, 2 * sizeof(unsigned long long), hipMemcpyDeviceToHost));
        st.unique = (int)(ctr[0] / reps);            // counters accumulate across reps
        int hits = 0;
        for (auto& r : runs) {
            hits += __builtin_popcount(r.lane_mask);
            // experts hit by the draft lane (lane 0) AND needing P1: the mixed-plan case
            // where per-lane plane selection matters
            if ((r.lane_mask & 1u) && r.p1_mask) st.shared++;
        }
        st.dedup = hits > 0 ? (double)(ctr[0] / reps) / (double)hits : 0.0;
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        st.bw_gbps = ((double)ctr[1] / ((double)ms / 1000.0)) / 1e9;  // ctr[1] already total

        // correctness reference (reps==1 only)
        if (reps == 1) {
            std::vector<float> out_ref((size_t)LANES * EXP_N, 0.0f);
            cpu_reference(runs, p0_pool, p1_pool, acts, act_scales, out_ref);
            int shown = 0;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                const double a = st.out_dev[i], b = out_ref[i];
                if (a != b) {
                    st.mism++;
                    const double ad = std::fabs(a - b);
                    st.max_abs = std::max(st.max_abs, ad);
                    st.max_rel = std::max(st.max_rel,
                        ad / std::max(1e-9, std::fabs(b)));
                    if (getenv("MICA_DEBUG") && shown < 6)
                        fprintf(stderr, "dbg mismatch[%zu]: dev=%.6g ref=%.6g\n",
                                i, a, b);
                    shown++;
                }
            }
        }

        HIP_CHECK(hipFree(d_plan)); HIP_CHECK(hipFree(d_le)); HIP_CHECK(hipFree(d_runs));
        HIP_CHECK(hipFree(d_n)); HIP_CHECK(hipFree(d_ctr)); HIP_CHECK(hipFree(d_acts));
        HIP_CHECK(hipFree(d_as)); HIP_CHECK(hipFree(d_out));
        HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
        return st;
    };

    // ================= Phase 1: integer probe (BIT-EXACT, unit scales) =================
    fill_scales(p0_pool, 1.0f, 1.0f, true);
    HIP_CHECK(hipMemcpy(d_p0, p0_pool.data(), p0_pool.size(), hipMemcpyHostToDevice));
    {
        Trace t = make_trace(rng, 0.5, 0.3);
        Stats st = real_run(t, /*p1_lanes=*/1, /*reps=*/1, /*unit_scales=*/true);
        const bool ok = (st.mism == 0);
        printf("[phase1 int-exact] unique=%d dedup=%.3f mismatches=%zu -> %s\n",
               st.unique, st.dedup, st.mism, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // ================= Phase 1b: MIXED plane plan (draft P0-only, refine+verify P1) =================
    // The production case: a P0-only lane shares experts with P1 lanes, so the kernel must
    // keep the draft lane on P0-only levels while the P1 word is read once per expert.
    // Own rng stream (reseeded, restored below) so phases 2-4 keep their original traces.
    // Self-validating: FAILs if no trial produced a shared (draft & P1) expert.
    {
        const std::mt19937 saved = rng;
        rng.seed(7);
        int total_mism = 0, shared_total = 0;
        for (int trial = 0; trial < 5; ++trial) {
            Trace t = make_trace(rng, 0.5, 0.3);
            Stats st = real_run(t, /*p1_lanes=*/2, /*reps=*/1, /*unit_scales=*/true);
            total_mism += (int)st.mism; shared_total += st.shared;
            printf("[phase1b MIXED   ] trial=%d unique=%d shared(draft&P1)=%d "
                   "mismatches=%zu (of %zu cells)\n",
                   trial, st.unique, st.shared, st.mism, st.out_dev.size());
        }
        const bool ok = (total_mism == 0) && (shared_total > 0);
        printf("[phase1b MIXED   ] total mismatches=%d over %d shared experts -> %s\n",
               total_mism, shared_total, ok ? "PASS" : "FAIL");
        if (!ok) failures++;

        // ================= Phase 1c: P0-ONLY plan (no lane pulls P1) — the byte-saving path =====
        Trace t = make_trace(rng, 0.5, 0.3);
        Stats st = real_run(t, /*p1_lanes=*/0, /*reps=*/1, /*unit_scales=*/true);
        const bool ok0 = (st.mism == 0);
        printf("[phase1c P0-only ] unique=%d mismatches=%zu -> %s\n",
               st.unique, st.mism, ok0 ? "PASS" : "FAIL");
        if (!ok0) failures++;
        rng = saved;
    }

    // ================= Phase 2: scaled correctness (tolerance) =================
    fill_scales(p0_pool, 0.5f, 2.0f, false);
    HIP_CHECK(hipMemcpy(d_p0, p0_pool.data(), p0_pool.size(), hipMemcpyHostToDevice));
    {
        Trace t = make_trace(rng, 0.5, 0.3);
        Stats st = real_run(t, /*p1_lanes=*/1, /*reps=*/1, /*unit_scales=*/false);
        // Device reduces in float, reference in double: per-term rounding ~2^-24 on
        // |acc*d| up to ~3e4 gives ~0.01 abs noise before act_scale; near-zero cells
        // amplify RELATIVE error. Criterion: absolute bound (stated assumption).
        const double atol = 0.05;
        const bool ok = (st.max_abs < atol);
        printf("[phase2 scaled   ] unique=%d dedup=%.3f max_abs=%.4g (atol %.2g) "
               "max_rel=%.2e -> %s\n",
               st.unique, st.dedup, st.max_abs, atol, st.max_rel, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // ================= Phase 2b: MIXED plan with fp16 scales (tolerance) =================
    {
        const std::mt19937 saved = rng;
        rng.seed(7);                                  // same trace sequence as phase 1b
        const double atol = 0.05;
        double max_abs = 0, max_rel = 0; int shared_total = 0;
        for (int trial = 0; trial < 5; ++trial) {
            Trace t = make_trace(rng, 0.5, 0.3);
            Stats st = real_run(t, /*p1_lanes=*/2, /*reps=*/1, /*unit_scales=*/false);
            max_abs = std::max(max_abs, st.max_abs); max_rel = std::max(max_rel, st.max_rel);
            shared_total += st.shared;
        }
        const bool ok = (max_abs < atol) && (shared_total > 0);
        printf("[phase2b MIXED   ] 5 trials, shared=%d max_abs=%.4g (atol %.2g) "
               "max_rel=%.2e -> %s\n",
               shared_total, max_abs, atol, max_rel, ok ? "PASS" : "FAIL");
        if (!ok) failures++;
        rng = saved;
    }

    // ================= Phase 3: perf (best-case correlation) =================
    {
        Trace t = make_trace(rng, 1.0, 0.5);
        Stats st = real_run(t, /*p1_lanes=*/1, /*reps=*/20, /*unit_scales=*/false);
        printf("[phase3 perf     ] unique=%d dedup=%.3f bw=%.1f GB/s "
               "(RX 6800 GDDR6 peak 512 GB/s)\n", st.unique, st.dedup, st.bw_gbps);
    }

    // ================= Phase 4: bandwidth probe at scale =================
    // All 256 experts as unique runs (lane 0 only, P0-only): 256 blocks x 512 rows
    // x 144 B = 18.9 MB streamed per rep. This measures the weight-streaming path
    // at a size where launch overhead no longer dominates.
    {
        std::vector<WaveExpertRun> runs(NUM_EXPERTS);
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            runs[e].expert_id = (uint32_t)e;
            runs[e].lane_mask = 1; runs[e].p1_mask = 0;
            runs[e].pad[0] = runs[e].pad[1] = 0;
        }
        WaveExpertRun* d_runs; HIP_CHECK(hipMalloc(&d_runs, runs.size() * sizeof(WaveExpertRun)));
        HIP_CHECK(hipMemcpy(d_runs, runs.data(), runs.size() * sizeof(WaveExpertRun),
                            hipMemcpyHostToDevice));
        std::vector<int8_t> acts((size_t)LANES * EXP_K, 3);
        std::vector<float> act_scales(LANES, 1.0f);
        int8_t* d_acts; float* d_as; float* d_out; unsigned long long* d_ctr;
        HIP_CHECK(hipMalloc(&d_acts, acts.size()));
        HIP_CHECK(hipMemcpy(d_acts, acts.data(), acts.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_as, act_scales.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_as, act_scales.data(), act_scales.size() * sizeof(float),
                            hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_out, (size_t)LANES * EXP_N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ctr, 2 * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_ctr, 0, 2 * sizeof(unsigned long long)));
        const int REPS = 30;
        const int CHUNKS = 8;   // 256 experts x 8 row-chunks = 2048 waves
        hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
        HIP_CHECK(hipEventRecord(e0));
        for (int i = 0; i < REPS; ++i)
            wave_expert_run_kernel<<<NUM_EXPERTS * CHUNKS, 32>>>(
                d_runs, NUM_EXPERTS, d_p0, d_p1, d_acts, d_as, d_out, d_ctr, d_ctr + 1,
                0, CHUNKS);
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        unsigned long long ctr[2];
        HIP_CHECK(hipMemcpy(ctr, d_ctr, 2 * sizeof(unsigned long long), hipMemcpyDeviceToHost));
        const double bytes_per_rep = (double)NUM_EXPERTS * EXP_N * ROW_BYTES_P0;  // analytic
        const double bw = bytes_per_rep * REPS / ((double)ms / 1000.0) / 1e9;
        printf("[phase4 bw-probe ] 256 experts, %.1f MB/rep, %.1f ms -> %.1f GB/s "
               "(RX 6800 GDDR6 peak 512 GB/s)\n",
               bytes_per_rep / 1e6, ms, bw);
        HIP_CHECK(hipFree(d_runs)); HIP_CHECK(hipFree(d_acts)); HIP_CHECK(hipFree(d_as));
        HIP_CHECK(hipFree(d_out)); HIP_CHECK(hipFree(d_ctr));
        HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
    }

    HIP_CHECK(hipFree(d_p0)); HIP_CHECK(hipFree(d_p1));
    printf("failures=%d\n", failures);
    return failures ? 1 : 0;
}
