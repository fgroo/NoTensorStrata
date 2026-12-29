// ncx_sdot4_dev_check.hip - device side of the gguf-sdot4 numerics check. Compiles the SAME header decoder the engine
// compiles (ncx_gguf_iq.hpp device section: gguf_chunk_to_i8 / gguf_section_scale) for gfx1030 and decodes every
// chunk of every section of every superblock of the given rows; it also recomputes the gguf-expdec dp4a form's words
// (strata::hip_compat::apply_signs_nib_pos on the same codebook lookups, the expressions of dot_*_sb_q8) and counts
// word mismatches and integer-dot mismatches (random int8 activations) against them on the device.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <hip/hip_runtime.h>

#define GGML_COMMON_IMPL_HIP
#include "strata/quant/strata-quant-common.h"
#define NCX_GGUF_IQ_DEVICE_ONLY
#include "nemochonk_gguf_iq.hpp"

using namespace nemochonk::gguf_iq;

// dp4a-form words of one 4-weight half chunk (the expressions of dot_iq3xxs_sb_q8 / dot_iq3s_sb_q8 / dot_iq2*_sb_q8)
__device__ __forceinline__ void dp4a_form_words(int code, const uint8_t* sb, int ib32, int lc, uint32_t& gl, uint32_t& gh) {
    const uint32_t* lut = codebook_dev(code);
    switch (code) {
        case CODE_IQ3_XXS: {
            const uint32_t aux32 = ld_u32_le(sb + 66 + 4 * ib32);
            const uint32_t qpair = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const uint32_t v = (aux32 >> (7 * lc)) & 0x7Fu;
            const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
            gl = (uint32_t)strata::hip_compat::apply_signs_nib_pos(lut[qpair & 0xFFu], sg);
            gh = (uint32_t)strata::hip_compat::apply_signs_nib_pos(lut[qpair >> 8], sg >> 4);
            break;
        }
        case CODE_IQ3_S: {
            const uint8_t qhb = sb[66 + ib32];
            const uint32_t qpair = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const uint8_t sg = sb[74 + 4 * ib32 + lc];
            gl = (uint32_t)strata::hip_compat::apply_signs_nib_pos(lut[(qpair & 0xFFu) | (uint32_t)((qhb << (8 - 2 * lc)) & 0x100)], sg);
            gh = (uint32_t)strata::hip_compat::apply_signs_nib_pos(lut[(qpair >> 8) | (uint32_t)((qhb << (7 - 2 * lc)) & 0x100)], sg >> 4);
            break;
        }
        case CODE_IQ2_XXS: {
            const uint32_t aux0 = ld_u32_le(sb + 2 + 8 * ib32);
            const uint32_t aux1 = ld_u32_le(sb + 2 + 8 * ib32 + 4);
            const uint2 gp = make_uint2(lut[2 * ((aux0 >> (8 * lc)) & 0xFFu) + 0], lut[2 * ((aux0 >> (8 * lc)) & 0xFFu) + 1]);
            const uint32_t v = (aux1 >> (7 * lc)) & 0x7Fu;
            const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
            gl = (uint32_t)strata::hip_compat::apply_signs_nib_pos(gp.x, sg);
            gh = (uint32_t)strata::hip_compat::apply_signs_nib_pos(gp.y, sg >> 4);
            break;
        }
        case CODE_IQ2_XS: {
            const uint32_t qv = (uint32_t)ld_u16_le(sb + 2 + 8 * ib32 + 2 * lc);
            const uint2 gp = make_uint2(lut[2 * (qv & 0x1FFu) + 0], lut[2 * (qv & 0x1FFu) + 1]);
            const uint32_t v = qv >> 9;
            const uint32_t sg = v ^ ((__popc(v) & 1u) << 7);
            gl = (uint32_t)strata::hip_compat::apply_signs_nib_pos(gp.x, sg);
            gh = (uint32_t)strata::hip_compat::apply_signs_nib_pos(gp.y, sg >> 4);
            break;
        }
        case CODE_IQ2_S: {
            const uint32_t idx = (uint32_t)sb[2 + 4 * ib32 + lc] | (uint32_t)((sb[66 + ib32] << (8 - 2 * lc)) & 0x300);
            const uint2 gp = make_uint2(lut[2 * idx + 0], lut[2 * idx + 1]);
            const uint8_t sg = sb[34 + 4 * ib32 + lc];
            gl = (uint32_t)strata::hip_compat::apply_signs_nib_pos(gp.x, sg);
            gh = (uint32_t)strata::hip_compat::apply_signs_nib_pos(gp.y, sg >> 4);
            break;
        }
        default: gl = 0u; gh = 0u; break;
    }
}

// grid (nrec, max_nsb), 8 threads = sections. Thread = section ib32 of superblock sbi of record rec:
// out[(sec_off[rec] + sbi * 8 + ib32) * 9 + 0..7] = chunk words (w0,w1 x lc), +8 = scale word (db float bits | packed dual)
__global__ void k_dec(const uint8_t* __restrict__ rows, const int* __restrict__ rec_off, const int* __restrict__ rec_code,
                      const int* __restrict__ rec_nsb, const int* __restrict__ rec_sbb, const int* __restrict__ sec_off,
                      uint32_t* __restrict__ out, const int8_t* __restrict__ x8, unsigned long long* __restrict__ mism) {
    const int rec = blockIdx.x, sbi = blockIdx.y, ib32 = threadIdx.x;
    if (sbi >= rec_nsb[rec]) return;
    const int code = rec_code[rec], sbb = rec_sbb[rec];
    const uint8_t* sb = rows + rec_off[rec] + (size_t)sbi * sbb;
    uint32_t* o = out + ((size_t)sec_off[rec] + (size_t)sbi * 8 + ib32) * 9;
    const int8_t* x = x8 + (((size_t)sec_off[rec] + (size_t)sbi * 8 + ib32) * 32);
    for (int lc = 0; lc < 4; ++lc) {
        uint32_t w0, w1, gl, gh;
        gguf_chunk_to_i8(code, sb, ib32, lc, w0, w1);
        dp4a_form_words(code, sb, ib32, lc, gl, gh);
        if (w0 != gl || w1 != gh) atomicAdd(mism + 0, 1ULL);
        int a = __dp4a((int)w0, *(const int*)(x + 8 * lc), 0);
        a = __dp4a((int)w1, *(const int*)(x + 8 * lc + 4), a);
        int b = __dp4a((int)gl, *(const int*)(x + 8 * lc), 0);
        b = __dp4a((int)gh, *(const int*)(x + 8 * lc + 4), b);
        if (a != b) atomicAdd(mism + 1, 1ULL);
        o[2 * lc + 0] = w0;
        o[2 * lc + 1] = w1;
    }
    const GgufSecScale ss = gguf_section_scale(code, sb, ib32);
    o[8] = gguf_dual_scale(code) ? ss.packed : __float_as_uint(ss.db);
}

// rows: concatenated record bytes; rec_off/code/nsb/sbb per record; sec_off = sections before record rec; out: 9 words per section
extern "C" int dev_decode_all(const uint8_t* h_rows, size_t rows_bytes, const int* rec_off, const int* rec_code,
                              const int* rec_nsb, const int* rec_sbb, const int* sec_off, int nrec, int max_nsb,
                              uint32_t* h_out, unsigned long long* h_mism) {
    uint8_t* d_rows = nullptr; int *d_off = nullptr, *d_code = nullptr, *d_nsb = nullptr, *d_sbb = nullptr, *d_sec = nullptr;
    uint32_t* d_out = nullptr; unsigned long long* d_mism = nullptr; int8_t* d_x = nullptr;
    const size_t nsec = (size_t)sec_off[nrec];
    hipMalloc(&d_rows, rows_bytes); hipMalloc(&d_off, nrec * 4); hipMalloc(&d_code, nrec * 4);
    hipMalloc(&d_nsb, nrec * 4); hipMalloc(&d_sbb, nrec * 4); hipMalloc(&d_sec, (nrec + 1) * 4);
    hipMalloc(&d_out, nsec * 9 * 4); hipMalloc(&d_mism, 16); hipMalloc(&d_x, nsec * 32);
    std::vector<int8_t> hx(nsec * 32);
    uint64_t s = 0x243F6A8885A308D3ull;
    for (auto& v : hx) { s += 0x9E3779B97F4A7C15ull; s ^= s >> 30; s *= 0xBF58476D1CE4E5B9ull; s ^= s >> 27; v = (int8_t)(s >> 56); }
    hipMemcpy(d_rows, h_rows, rows_bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_off, rec_off, nrec * 4, hipMemcpyHostToDevice); hipMemcpy(d_code, rec_code, nrec * 4, hipMemcpyHostToDevice);
    hipMemcpy(d_nsb, rec_nsb, nrec * 4, hipMemcpyHostToDevice); hipMemcpy(d_sbb, rec_sbb, nrec * 4, hipMemcpyHostToDevice);
    hipMemcpy(d_sec, sec_off, (nrec + 1) * 4, hipMemcpyHostToDevice);
    hipMemcpy(d_x, hx.data(), hx.size(), hipMemcpyHostToDevice);
    hipMemset(d_mism, 0, 16);
    hipLaunchKernelGGL(k_dec, dim3(nrec, max_nsb), dim3(8), 0, 0, d_rows, d_off, d_code, d_nsb, d_sbb, d_sec, d_out, d_x, d_mism);
    hipError_t e = hipDeviceSynchronize();
    if (e != hipSuccess) { std::fprintf(stderr, "hip error %s\n", hipGetErrorString(e)); return 1; }
    hipMemcpy(h_out, d_out, nsec * 9 * 4, hipMemcpyDeviceToHost);
    hipMemcpy(h_mism, d_mism, 16, hipMemcpyDeviceToHost);
    hipFree(d_rows); hipFree(d_off); hipFree(d_code); hipFree(d_nsb); hipFree(d_sbb); hipFree(d_sec); hipFree(d_out); hipFree(d_mism); hipFree(d_x);
    return 0;
}
