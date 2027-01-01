// engine/src/core/rad_qwen4_loader.cpp
#include "strata/core/rad_qwen4_loader.hpp"

#include "strata/artifact/rad_dequant.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/rad_native_kernels.hpp"
#include "strata/kernels/rad_native_perm.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace strata::core {
namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t f32_to_f16_rne(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    int32_t he = static_cast<int32_t>(exp) - 127 + 15;
    if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (he <= 0) {
        if (he < -10) return static_cast<uint16_t>(sign);
        uint32_t m = mant | 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - he);
        uint32_t half = 1u << (shift - 1u);
        uint32_t r = (m + half - 1u + ((m >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) {
        r = 0u;
        ++he;
        if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | (r >> 13));
}

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) {
        if (m == 0u) return s ? -0.0f : 0.0f;
        const float v = static_cast<float>(m) * (1.0f / 512.0f);  // 2^-6 * (m / 8) = m / 512
        return s ? -v : v;
    }
    if (e == 15u && m == 7u) return 0.0f;  // NaN in E4M3FN -> 0
    const uint32_t f_exp = e + (127u - 7u);
    const uint32_t u = (s << 31) | (f_exp << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint64_t align256(uint64_t v) noexcept { return (v + 255ull) & ~255ull; }

struct StagedEntry {
    std::string name;
    WeightRef ref;
    std::vector<uint8_t> bytes;
    uint64_t arena_off = 0;
};

void decode_entry_to_bf16(const strata::rad::EntryView& e, std::vector<uint16_t>& dst) {
    int64_t rows = 0, cols = 0;
    e.view(&rows, &cols);
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    dst.resize(total);
    const RadEncoding& enc = e.encoding();
    // Fast path 1: raw plain BF16
    if (rad_enc_is(&enc, "plain") && enc.n_planes == 1 && enc.plane[0].dtype == RAD_BF16) {
        std::memcpy(dst.data(), e.plane(0).data, total * 2u);
        return;
    }
    // Fast path 2: FP8 E4M3 * F32[1xG] (hyper-connection weights)
    if (rad_enc_is(&enc, "affine") && enc.n_planes == 2 &&
        enc.plane[0].dtype == RAD_F8E4M3 && enc.plane[1].dtype == RAD_F32 &&
        rad_enc_fwht(&enc) == 0 && enc.plane[1].block[0] == 1 && enc.plane[1].block[1] > 0) {
        const int64_t grp = enc.plane[1].block[1];
        const int64_t ng = cols / grp;
        const uint8_t* codes = e.plane(0).data;
        const float* scales = reinterpret_cast<const float*>(e.plane(1).data);
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* cr = codes + (size_t)r * (size_t)cols;
            const float* sr = scales + (size_t)r * (size_t)ng;
            uint16_t* dr = dst.data() + (size_t)r * (size_t)cols;
            for (int64_t g = 0; g < ng; ++g) {
                const float sc = sr[g];
                const int64_t c0 = g * grp;
                for (int64_t i = 0; i < grp; ++i) {
                    dr[c0 + i] = f32_to_bf16_rne(fp8_e4m3_to_f32(cr[c0 + i]) * sc);
                }
            }
        }
        return;
    }
    // General fallback: reference rad_dequant (handles IQ8R/fwht128 PLE key/value, etc.)
    std::vector<float> fbuf(total);
    std::string why;
    if (!strata::rad::decode_rows(e, 0, rows, fbuf.data(), &why)) {
        throw std::runtime_error("rad decode_rows(" + std::string(e.name) + "): " + why);
    }
    for (size_t i = 0; i < total; ++i) dst[i] = f32_to_bf16_rne(fbuf[i]);
}

void decode_entry_to_f32(const strata::rad::EntryView& e, std::vector<float>& dst) {
    int64_t rows = 0, cols = 0;
    e.view(&rows, &cols);
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    dst.resize(total);
    const RadEncoding& enc = e.encoding();
    if (rad_enc_is(&enc, "plain") && enc.n_planes == 1 && enc.plane[0].dtype == RAD_BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(e.plane(0).data);
        for (size_t i = 0; i < total; ++i) dst[i] = bf16_to_f32(src[i]);
        return;
    }
    if (rad_enc_is(&enc, "plain") && enc.n_planes == 1 && enc.plane[0].dtype == RAD_F32) {
        std::memcpy(dst.data(), e.plane(0).data, total * 4u);
        return;
    }
    std::string why;
    if (!strata::rad::decode_rows(e, 0, rows, dst.data(), &why)) {
        throw std::runtime_error("rad decode_rows(" + std::string(e.name) + "): " + why);
    }
}

void pack_trellis_matrix_into(const strata::artifact::RadWeightSource& rad,
                              uint64_t entry_idx, uint8_t* dst, uint64_t expected_bytes) {
    strata::artifact::RepackedTrellisTensor rt{};
    std::string err;
    if (!rad.repack_trellis_entry(entry_idx, &rt, &err)) {
        throw std::runtime_error("RadExpertSource repack: " + err);
    }
    const auto& td = rt.desc;
    const uint64_t units_b = rt.units.size();
    const uint64_t row_sc_b = td.has_col_scale ? (uint64_t)td.rows * sizeof(float)
                                               : (uint64_t)rt.bf16_scale.size() * sizeof(uint16_t);
    const uint64_t col_sc_b = td.has_col_scale ? (uint64_t)rt.col_scale.size() * sizeof(float) : 0ull;
    const uint64_t total_b = (sizeof(strata::kernels::RadExpertMatrixHdr) + units_b + row_sc_b + col_sc_b + 63ull) & ~63ull;
    if (total_b != expected_bytes) {
        throw std::runtime_error("RadExpertSource: slab size mismatch (" + std::to_string(total_b) +
                                 " vs expected " + std::to_string(expected_bytes) + ")");
    }
    strata::kernels::RadExpertMatrixHdr hdr{};
    hdr.bits = td.bits;
    hdr.rows = static_cast<uint32_t>(td.rows);
    hdr.cols = static_cast<uint32_t>(td.cols);
    hdr.run_tiles = td.run_tiles;
    hdr.mad_a = td.mad_a;
    hdr.mad_b = td.mad_b;
    hdr.has_col_scale = td.has_col_scale ? 1u : 0u;
    hdr.units_off = sizeof(strata::kernels::RadExpertMatrixHdr);
    hdr.scale_off = static_cast<uint32_t>(hdr.units_off + units_b);
    hdr.col_scale_off = td.has_col_scale ? static_cast<uint32_t>(hdr.scale_off + row_sc_b) : 0u;
    hdr.total_bytes = static_cast<uint32_t>(total_b);

    std::memcpy(dst, &hdr, sizeof(hdr));
    std::memcpy(dst + hdr.units_off, rt.units.data(), units_b);
    uint64_t used_b = hdr.scale_off + row_sc_b;
    if (td.has_col_scale) {
        std::memcpy(dst + hdr.scale_off, rt.row_scale.data(), row_sc_b);
        std::memcpy(dst + hdr.col_scale_off, rt.col_scale.data(), col_sc_b);
        used_b = hdr.col_scale_off + col_sc_b;
    } else {
        std::memcpy(dst + hdr.scale_off, rt.bf16_scale.data(), row_sc_b);
    }
    if (used_b < total_b) {
        std::memset(dst + used_b, 0, static_cast<size_t>(total_b - used_b));
    }
}

}  // namespace

RadDenseRuntime::~RadDenseRuntime() { unload(); }

void RadDenseRuntime::unload() {
    for (void* p : device_allocs_) {
        if (p) (void)cudaFree(p);
    }
    device_allocs_.clear();
    if (dense_arena_) { (void)cudaFree(dense_arena_); dense_arena_ = nullptr; }
    if (q8_1_scratch_) { (void)cudaFree(q8_1_scratch_); q8_1_scratch_ = nullptr; }
    strata::kernels::rad_native_clear_gdn_v_perms();
    trellis_descs_.clear();
    iq8r_descs_.clear();
    arena_bytes_ = 0;
    native_bytes_ = 0;
}

bool RadDenseRuntime::read_ple_consts(const strata::artifact::RadWeightSource& rad,
                                      std::vector<uint64_t>& mult,
                                      std::vector<uint64_t>& vocab_sizes,
                                      std::vector<uint64_t>& offsets,
                                      std::string& err) {
    mult.clear(); vocab_sizes.clear(); offsets.clear();
    const auto& f = rad.file();
    auto read_i64 = [&](const char* name, std::vector<uint64_t>& out) -> bool {
        auto eo = f.find_entry(name);
        if (!eo) return false;
        const auto p0 = eo->plane(0);
        const size_t n = p0.bytes / sizeof(int64_t);
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, p0.data + i * 8u, 8u);
            out[i] = static_cast<uint64_t>(v);
        }
        return true;
    };
    const bool a = read_i64("blk.1.ple_mult", mult);
    const bool b = read_i64("blk.1.ple_vocab_sizes", vocab_sizes);
    const bool c = read_i64("blk.1.ple_offsets", offsets);
    if (!(a && b && c)) {
        err = "pack.rad is missing blk.1.ple_{mult,vocab_sizes,offsets}";
        return false;
    }
    return true;
}

bool RadDenseRuntime::load(const strata::artifact::RadWeightSource& rad, const ModelGeometry& g,
                           WeightTable& wt, std::string& err) {
    unload();
    try {
        const auto& rf = rad.file();
        // Check gguf_source metadata: HF-converted pack.rad stores zero-centered RMSNorm weights (wadd=+1.0f),
        // except ssm_norm.weight which is always plain weight * x (wadd=0.0f).
        int64_t gguf_src = 0;
        if (!rf.get_i("qwen4exp.gguf_source", &gguf_src)) (void)rf.get_i("gguf_source", &gguf_src);
        const float wadd = (gguf_src != 0) ? 0.0f : 1.0f;

        std::vector<StagedEntry> staged;
        staged.reserve(600);

        auto req_entry = [&](const std::string& name) -> strata::rad::EntryView {
            auto eo = rf.find_entry(name);
            if (!eo) throw std::runtime_error("pack.rad missing required tensor: " + name);
            return *eo;
        };

        auto add_bf16 = [&](const std::string& dst_name, const uint16_t* data, int64_t ne0, int64_t ne1) {
            StagedEntry se;
            se.name = dst_name;
            se.ref.ne0 = ne0;
            se.ref.ne1 = ne1;
            se.ref.elements = (ne1 > 0) ? (ne0 * ne1) : ne0;
            se.ref.bytes = static_cast<uint64_t>(se.ref.elements) * 2ull;
            se.ref.kind = WeightKind::Bf16InF32;
            se.ref.resident = true;
            se.bytes.resize(static_cast<size_t>(se.ref.bytes));
            std::memcpy(se.bytes.data(), data, se.bytes.size());
            staged.push_back(std::move(se));
        };

        auto add_f16 = [&](const std::string& dst_name, const uint16_t* data, int64_t ne0, int64_t ne1) {
            StagedEntry se;
            se.name = dst_name;
            se.ref.ne0 = ne0;
            se.ref.ne1 = ne1;
            se.ref.elements = (ne1 > 0) ? (ne0 * ne1) : ne0;
            se.ref.bytes = static_cast<uint64_t>(se.ref.elements) * 2ull;
            se.ref.kind = WeightKind::Verbatim;
            se.ref.resident = true;
            se.bytes.resize(static_cast<size_t>(se.ref.bytes));
            std::memcpy(se.bytes.data(), data, se.bytes.size());
            staged.push_back(std::move(se));
        };

        auto add_f32 = [&](const std::string& dst_name, const float* data, int64_t ne0, int64_t ne1) {
            StagedEntry se;
            se.name = dst_name;
            se.ref.ne0 = ne0;
            se.ref.ne1 = ne1;
            se.ref.elements = (ne1 > 0) ? (ne0 * ne1) : ne0;
            se.ref.bytes = static_cast<uint64_t>(se.ref.elements) * 4ull;
            se.ref.kind = WeightKind::F32;
            se.ref.resident = true;
            se.bytes.resize(static_cast<size_t>(se.ref.bytes));
            std::memcpy(se.bytes.data(), data, se.bytes.size());
            staged.push_back(std::move(se));
        };

        auto stage_norm = [&](const std::string& rad_name, const std::string& dst_name, float add_val) {
            std::vector<float> v;
            decode_entry_to_f32(req_entry(rad_name), v);
            if (add_val != 0.0f) {
                for (float& x : v) x += add_val;
            }
            add_f32(dst_name, v.data(), static_cast<int64_t>(v.size()), 0);
        };

        auto stage_bf16_mat = [&](const std::string& rad_name, const std::string& dst_name, int64_t ne0, int64_t ne1) {
            std::vector<uint16_t> v;
            decode_entry_to_bf16(req_entry(rad_name), v);
            const int64_t expect = (ne1 > 0) ? (ne0 * ne1) : ne0;
            if ((int64_t)v.size() != expect) {
                throw std::runtime_error(rad_name + ": element count mismatch (" + std::to_string(v.size()) +
                                         " vs " + std::to_string(expect) + ")");
            }
            add_bf16(dst_name, v.data(), ne0, ne1);
        };

        // Allocate shared Q8_1 scratch for native projections (up to 16 tokens x 4096 cols)
        const size_t q8_bytes = strata::kernels::native_q8_1_bytes(4096, 16);
        if (cudaMalloc(&q8_1_scratch_, q8_bytes) != cudaSuccess) {
            err = "rad loader: cudaMalloc q8_1_scratch failed";
            return false;
        }

        auto dev_alloc_copy = [&](const void* src, size_t nbytes) -> void* {
            void* d = nullptr;
            if (cudaMalloc(&d, nbytes) != cudaSuccess) {
                throw std::runtime_error("rad loader: cudaMalloc(" + std::to_string(nbytes) + ") failed");
            }
            if (cudaMemcpy(d, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void)cudaFree(d);
                throw std::runtime_error("rad loader: cudaMemcpy(" + std::to_string(nbytes) + ") failed");
            }
            device_allocs_.push_back(d);
            native_bytes_ += nbytes;
            return d;
        };

        // Map of native WeightRefs to attach into wt.table_ after arena upload
        std::map<std::string, WeightRef> native_refs;

        auto upload_trellis = [&](const std::string& rad_name,
                                  const std::vector<std::tuple<std::string, int64_t, int64_t>>& splits) {
            strata::artifact::RepackedTrellisTensor rt{};
            std::string rerr;
            if (!rad.repack_trellis_entry(rad_name, &rt, &rerr)) {
                throw std::runtime_error("rad loader: repack " + rad_name + ": " + rerr);
            }
            const auto& td = rt.desc;
            const uint32_t nkb = static_cast<uint32_t>(td.cols / 128);
            const size_t unit_dw = (size_t)td.bits * 64u;  // 2*B*32 dwords per 16x128 tile
            auto* d_units = static_cast<uint32_t*>(dev_alloc_copy(rt.units.data(), rt.units.size()));
            float* d_row_sc = nullptr;
            float* d_col_sc = nullptr;
            uint16_t* d_bf16_sc = nullptr;
            if (td.has_col_scale) {
                d_row_sc = static_cast<float*>(dev_alloc_copy(rt.row_scale.data(), rt.row_scale.size() * sizeof(float)));
                d_col_sc = static_cast<float*>(dev_alloc_copy(rt.col_scale.data(), rt.col_scale.size() * sizeof(float)));
            } else {
                d_bf16_sc = static_cast<uint16_t*>(dev_alloc_copy(rt.bf16_scale.data(), rt.bf16_scale.size() * sizeof(uint16_t)));
            }
            for (const auto& [dst_name, row0, nrows] : splits) {
                if ((row0 % (int64_t)(td.run_tiles * 16u)) != 0 || (nrows % 16) != 0) {
                    throw std::runtime_error("rad loader: trellis split " + dst_name + " not aligned to run boundary");
                }
                auto desc = std::make_unique<strata::kernels::RadTrellisLinearDesc>();
                desc->bits = td.bits;
                desc->rows = static_cast<uint32_t>(nrows);
                desc->cols = static_cast<uint32_t>(td.cols);
                desc->run_tiles = td.run_tiles;
                desc->mad_a = td.mad_a;
                desc->mad_b = td.mad_b;
                desc->has_col_scale = td.has_col_scale;
                desc->apply_fwht128 = (td.fwht_n == 128u);
                const size_t tile0 = static_cast<size_t>(row0 / 16);
                desc->d_units = d_units + tile0 * (size_t)nkb * unit_dw;
                desc->d_row_scale = d_row_sc ? (d_row_sc + row0) : nullptr;
                desc->d_col_scale = d_col_sc;
                desc->d_bf16_scale = d_bf16_sc ? (d_bf16_sc + (size_t)row0 * nkb) : nullptr;

                WeightRef ref{};
                ref.ne0 = td.cols;
                ref.ne1 = nrows;
                ref.elements = td.cols * nrows;
                ref.resident = false;
                ref.native_type = strata::kernels::kNativeTypeRadTrellis;
                ref.native_data = desc.get();
                ref.native_q8_1 = q8_1_scratch_;
                ref.native_bytes = (size_t)(nrows / 16) * (size_t)nkb * unit_dw * 4u;
                native_refs[dst_name] = ref;
                trellis_descs_.push_back(std::move(desc));
            }
        };

        auto upload_iq8r = [&](const std::string& rad_name,
                               const std::vector<std::tuple<std::string, int64_t, int64_t>>& splits) {
            const auto e = req_entry(rad_name);
            int64_t rows = 0, cols = 0;
            e.view(&rows, &cols);
            const RadEncoding& enc = e.encoding();
            const RadEncPlane* cp = &enc.plane[0];
            const RadEncPlane* sp = rad_enc_plane(&enc, "scale");
            if (!sp || cp->dtype != RAD_I8 || sp->dtype != RAD_BF16 || sp->block[1] != 128) {
                throw std::runtime_error("rad loader: expected i8*bf16[1x128] for " + rad_name);
            }
            const bool has_fwht = (rad_enc_fwht(&enc) == 128);
            const size_t nkb = static_cast<size_t>(cols / 128);
            const auto p_codes = e.plane(0);
            const auto p_scale = e.plane(static_cast<uint32_t>(sp - enc.plane));
            auto* d_codes = static_cast<uint32_t*>(dev_alloc_copy(p_codes.data, p_codes.bytes));
            auto* d_scale = static_cast<uint16_t*>(dev_alloc_copy(p_scale.data, p_scale.bytes));

            for (const auto& [dst_name, row0, nrows] : splits) {
                auto desc = std::make_unique<strata::kernels::RadIq8rLinearDesc>();
                desc->rows = static_cast<uint32_t>(nrows);
                desc->cols = static_cast<uint32_t>(cols);
                desc->apply_fwht128 = has_fwht;
                desc->d_codes = d_codes + (size_t)row0 * (size_t)(cols / 4);
                desc->d_bf16_scale = d_scale + (size_t)row0 * nkb;

                WeightRef ref{};
                ref.ne0 = cols;
                ref.ne1 = nrows;
                ref.elements = cols * nrows;
                ref.resident = false;
                ref.native_type = strata::kernels::kNativeTypeRadIq8r;
                ref.native_data = desc.get();
                ref.native_q8_1 = q8_1_scratch_;
                ref.native_bytes = (size_t)nrows * (size_t)cols + (size_t)nrows * nkb * 2u;
                native_refs[dst_name] = ref;
                iq8r_descs_.push_back(std::move(desc));
            }
        };

        // Top-level output hyper-connection
        const int64_t hc_dim = g.hc * g.n_embd;  // 8192
        stage_norm("output_hc_norm.weight", "output_hc_norm.weight", wadd);
        stage_bf16_mat("output_hc_down.weight", "output_hc_down.weight", hc_dim, g.hc_lr);
        stage_bf16_mat("output_hc_up.weight", "output_hc_up.weight", g.hc_lr, hc_dim);

        // Metadata-only stubs for output.weight and token_embd.weight
        {
            WeightRef wo{};
            wo.ne0 = g.n_embd; wo.ne1 = g.n_vocab; wo.elements = g.n_embd * g.n_vocab; wo.resident = false;
            native_refs["output.weight"] = wo;
            native_refs["token_embd.weight"] = wo;
        }

        // Per-layer weights (0..g.n_layers-1)
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            // Hyper-connections (notice rad uses attn_hc_* / ffn_hc_*, Strata uses hc_attn_* / hc_ffn_*)
            stage_norm(p + "attn_hc_norm.weight", p + "hc_attn_norm.weight", wadd);
            stage_bf16_mat(p + "attn_hc_down.weight", p + "hc_attn_down.weight", hc_dim, g.hc_lr);
            stage_bf16_mat(p + "attn_hc_up.weight", p + "hc_attn_up.weight", g.hc_lr, hc_dim);
            stage_bf16_mat(p + "attn_hc_inject.weight", p + "hc_attn_inject.weight", hc_dim, g.hc);

            stage_norm(p + "ffn_hc_norm.weight", p + "hc_ffn_norm.weight", wadd);
            stage_bf16_mat(p + "ffn_hc_down.weight", p + "hc_ffn_down.weight", hc_dim, g.hc_lr);
            stage_bf16_mat(p + "ffn_hc_up.weight", p + "hc_ffn_up.weight", g.hc_lr, hc_dim);
            stage_bf16_mat(p + "ffn_hc_inject.weight", p + "hc_ffn_inject.weight", hc_dim, g.hc);

            // MoE router + shared expert gate scalar + shared expert projections
            stage_bf16_mat(p + "ffn_gate_inp.weight", p + "ffn_gate_inp.weight", g.n_embd, g.n_expert);
            stage_bf16_mat(p + "ffn_gate_shexp.weight", p + "ffn_gate_inp_shexp.weight", g.n_embd, 0);
            upload_iq8r(p + "ffn_gate_up_shexp.weight", {
                {p + "ffn_gate_shexp.weight", 0, g.n_ff},
                {p + "ffn_up_shexp.weight", g.n_ff, g.n_ff}
            });
            upload_iq8r(p + "ffn_down_shexp.weight", {{p + "ffn_down_shexp.weight", 0, g.n_embd}});

            const bool is_full = ((l % 4) == 3);
            if (!is_full) {
                // GDN layer: HF/rad orders 32 V-heads as [kh=16, sub=2] while GGUF/Strata orders [sub=2, kh=16]:
                //   rad_h = (gguf_h % 16) * 2 + (gguf_h / 16)  (when gguf_src == 0)
                const int64_t qkv_dim = g.ssm_conv_channels;   // 8192
                const int64_t gate_dim = g.ssm_value_dim;      // 4096
                const int64_t hv = g.ssm_v_heads;              // 32
                const int64_t hk = g.ssm_k_heads;              // 16
                const int64_t hd = g.ssm_state_size;           // 128
                const int64_t v_per_k = hv / hk;               // 2
                const bool perm_v = (gguf_src == 0 && v_per_k == 2);
                auto vperm = [&](int64_t gh) -> int64_t {
                    return perm_v ? ((gh % hk) * v_per_k + (gh / hk)) : gh;
                };

                upload_trellis(p + "ssm_inz.weight", {
                    {p + "attn_qkv.weight", 0, qkv_dim},
                    {p + "attn_gate.weight", qkv_dim, gate_dim}
                });
                if (perm_v) {
                    strata::kernels::rad_native_register_gdn_v_perm(
                        native_refs.at(p + "attn_qkv.weight").native_data, static_cast<uint32_t>(2 * hk * hd));
                    strata::kernels::rad_native_register_gdn_v_perm(
                        native_refs.at(p + "attn_gate.weight").native_data, 0u);
                }

                // ssm_out.weight [2048, 4096]: permute 32 128-element column blocks bit-exact (FWHT-128 is per-block!)
                if (perm_v) {
                    const auto e = req_entry(p + "ssm_out.weight");
                    int64_t rows = 0, cols = 0;
                    e.view(&rows, &cols);
                    const RadEncoding& enc = e.encoding();
                    const RadEncPlane* sp = rad_enc_plane(&enc, "scale");
                    if (!sp || enc.plane[0].dtype != RAD_I8 || sp->dtype != RAD_BF16 || sp->block[1] != 128)
                        throw std::runtime_error("rad loader: expected i8*bf16[1x128] for " + p + "ssm_out.weight");
                    const size_t nkb = static_cast<size_t>(cols / 128);  // 32 == hv
                    const uint8_t* src_c = e.plane(0).data;
                    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(e.plane(static_cast<uint32_t>(sp - enc.plane)).data);
                    std::vector<uint8_t> pc(e.plane(0).bytes);
                    std::vector<uint16_t> ps((size_t)rows * nkb);
                    for (int64_t r = 0; r < rows; ++r) {
                        for (int64_t gh = 0; gh < hv; ++gh) {
                            const int64_t rh = vperm(gh);
                            std::memcpy(pc.data() + ((size_t)r * (size_t)cols + (size_t)gh * 128u),
                                        src_c + ((size_t)r * (size_t)cols + (size_t)rh * 128u), 128u);
                            ps[(size_t)r * nkb + (size_t)gh] = src_s[(size_t)r * nkb + (size_t)rh];
                        }
                    }
                    auto* d_codes = static_cast<uint32_t*>(dev_alloc_copy(pc.data(), pc.size()));
                    auto* d_scale = static_cast<uint16_t*>(dev_alloc_copy(ps.data(), ps.size() * 2u));
                    auto desc = std::make_unique<strata::kernels::RadIq8rLinearDesc>();
                    desc->rows = static_cast<uint32_t>(rows);
                    desc->cols = static_cast<uint32_t>(cols);
                    desc->apply_fwht128 = (rad_enc_fwht(&enc) == 128);
                    desc->d_codes = d_codes;
                    desc->d_bf16_scale = d_scale;
                    WeightRef ref{};
                    ref.ne0 = cols; ref.ne1 = rows; ref.elements = cols * rows; ref.resident = false;
                    ref.native_type = strata::kernels::kNativeTypeRadIq8r;
                    ref.native_data = desc.get();
                    ref.native_q8_1 = q8_1_scratch_;
                    ref.native_bytes = pc.size() + ps.size() * 2u;
                    native_refs[p + "ssm_out.weight"] = ref;
                    iq8r_descs_.push_back(std::move(desc));
                } else {
                    upload_iq8r(p + "ssm_out.weight", {{p + "ssm_out.weight", 0, g.n_embd}});
                }

                // ssm_ab.weight [64, 2048] -> rows 0..31 ssm_alpha, rows 32..63 ssm_beta (V-head permuted)
                std::vector<uint16_t> ab;
                decode_entry_to_bf16(req_entry(p + "ssm_ab.weight"), ab);
                std::vector<uint16_t> al_p((size_t)hv * (size_t)g.n_embd);
                std::vector<uint16_t> be_p((size_t)hv * (size_t)g.n_embd);
                for (int64_t gh = 0; gh < hv; ++gh) {
                    const int64_t rh = vperm(gh);
                    std::memcpy(al_p.data() + (size_t)gh * (size_t)g.n_embd,
                                ab.data() + (size_t)rh * (size_t)g.n_embd, (size_t)g.n_embd * 2u);
                    std::memcpy(be_p.data() + (size_t)gh * (size_t)g.n_embd,
                                ab.data() + (size_t)(hv + rh) * (size_t)g.n_embd, (size_t)g.n_embd * 2u);
                }
                add_bf16(p + "ssm_alpha.weight", al_p.data(), g.n_embd, hv);
                add_bf16(p + "ssm_beta.weight", be_p.data(), g.n_embd, hv);

                // ssm_a = -exp(ssm_a_log) (V-head permuted)
                std::vector<float> a_log, a_p((size_t)hv);
                decode_entry_to_f32(req_entry(p + "ssm_a_log"), a_log);
                for (int64_t gh = 0; gh < hv; ++gh) a_p[(size_t)gh] = -std::exp(a_log[(size_t)vperm(gh)]);
                add_f32(p + "ssm_a", a_p.data(), hv, 0);

                // ssm_dt.bias (F32, V-head permuted)
                {
                    std::vector<float> dt_r, dt_p((size_t)hv);
                    decode_entry_to_f32(req_entry(p + "ssm_dt.bias"), dt_r);
                    for (int64_t gh = 0; gh < hv; ++gh) dt_p[(size_t)gh] = dt_r[(size_t)vperm(gh)];
                    add_f32(p + "ssm_dt.bias", dt_p.data(), hv, 0);
                }
                // ssm_conv1d.weight (F32 [4, 8192], V channels [4096..8191] V-head permuted)
                {
                    std::vector<float> cv;
                    decode_entry_to_f32(req_entry(p + "ssm_conv1d.weight"), cv);
                    if (perm_v) {
                        std::vector<float> cv_p = cv;
                        const int64_t v_off = 2 * hk * hd;  // 4096
                        for (int64_t gh = 0; gh < hv; ++gh) {
                            const int64_t rh = vperm(gh);
                            std::memcpy(cv_p.data() + (size_t)(v_off + gh * hd) * 4u,
                                        cv.data() + (size_t)(v_off + rh * hd) * 4u, (size_t)hd * 4u * sizeof(float));
                        }
                        cv.swap(cv_p);
                    }
                    add_f32(p + "ssm_conv1d.weight", cv.data(), 4, qkv_dim);
                }
                // ssm_norm.weight (F32 [128], NO +1, shared across V-heads)
                stage_norm(p + "ssm_norm.weight", p + "ssm_norm.weight", 0.0f);
            } else {
                // Full attention + QSA indexer layer
                upload_trellis(p + "attn_qg.weight", {{p + "attn_q.weight", 0, g.n_head * 2 * g.head_dim}});
                upload_iq8r(p + "attn_k.weight", {{p + "attn_k.weight", 0, g.n_head_kv * g.head_dim}});
                upload_iq8r(p + "attn_v.weight", {{p + "attn_v.weight", 0, g.n_head_kv * g.head_dim}});
                upload_iq8r(p + "attn_output.weight", {{p + "attn_output.weight", 0, g.n_embd}});
                stage_norm(p + "attn_q_norm.weight", p + "attn_q_norm.weight", wadd);
                stage_norm(p + "attn_k_norm.weight", p + "attn_k_norm.weight", wadd);
                stage_norm(p + "qsa_q_norm.weight", p + "indexer.q_norm.weight", wadd);
                stage_norm(p + "qsa_k_norm.weight", p + "indexer.k_norm.weight", wadd);
                std::vector<uint16_t> qk;
                decode_entry_to_bf16(req_entry(p + "qsa_qk.weight"), qk);
                const int64_t q_rows = g.idx_q_heads * g.idx_key_dim;  // 512
                const int64_t k_rows = g.idx_key_dim;                   // 128
                add_bf16(p + "indexer.q_proj.weight", qk.data(), g.n_embd, q_rows);
                add_bf16(p + "indexer.k_proj.weight", qk.data() + (size_t)q_rows * (size_t)g.n_embd, g.n_embd, k_rows);
            }

            // PLE layer (blk.1)
            if (l == 1 && rf.find_entry("blk.1.ple_conv.weight")) {
                std::vector<float> pcv;
                decode_entry_to_f32(req_entry("blk.1.ple_conv.weight"), pcv);
                std::vector<uint16_t> pcv_f16(pcv.size());
                for (size_t i = 0; i < pcv.size(); ++i) pcv_f16[i] = f32_to_f16_rne(pcv[i]);
                add_f16("blk.1.ple_conv1d.weight", pcv_f16.data(), 4, hc_dim);
                stage_bf16_mat("blk.1.ple_key.weight", "blk.1.ple_key.weight", g.n_embd, hc_dim);
                stage_bf16_mat("blk.1.ple_value.weight", "blk.1.ple_value.weight", g.n_embd, g.n_embd);
                stage_norm("blk.1.ple_norm_conv.weight", "blk.1.ple_norm_conv.weight", wadd);
                stage_norm("blk.1.ple_norm_key.weight", "blk.1.ple_norm_key.weight", wadd);
                stage_norm("blk.1.ple_norm_query.weight", "blk.1.ple_norm_query.weight", wadd);
            }
        }

        // Compute total dense arena size and upload in one contiguous VRAM allocation
        uint64_t total_arena = 0;
        for (auto& se : staged) {
            se.arena_off = total_arena;
            total_arena += align256(se.ref.bytes);
        }
        if (cudaMalloc(&dense_arena_, total_arena) != cudaSuccess) {
            err = "rad loader: cudaMalloc dense arena (" + std::to_string(total_arena >> 20) + " MiB) failed";
            unload();
            return false;
        }
        arena_bytes_ = total_arena;

        std::vector<uint8_t> host_arena(static_cast<size_t>(total_arena), 0u);
        for (const auto& se : staged) {
            std::memcpy(host_arena.data() + se.arena_off, se.bytes.data(), se.bytes.size());
        }
        if (cudaMemcpy(dense_arena_, host_arena.data(), total_arena, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "rad loader: cudaMemcpy dense arena failed";
            unload();
            return false;
        }

        // Populate WeightTable::table_
        wt.table_.clear();
        for (auto& se : staged) {
            se.ref.data = static_cast<const uint8_t*>(dense_arena_) + se.arena_off;
            wt.table_[se.name] = se.ref;
        }
        for (const auto& [name, ref] : native_refs) {
            wt.table_[name] = ref;
        }
        wt.report_.tensors = wt.table_.size();
        wt.report_.arena_bytes = arena_bytes_;
        strata::kernels::rad_native_prealloc_scratch();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        unload();
        return false;
    }
}

// ============================================================================
// RadExpertSource: lazy lock-free repacker for 10,240 u4 trellis experts
// ============================================================================
RadExpertSource::~RadExpertSource() { close(); }

void RadExpertSource::close() {
    dev_slices_.clear();
    registered_slices_ = 0;
    if (pinned_arena_) {
        pinned_arena_.reset();
        arena_ = nullptr;
        arena_size_ = 0;
    } else if (arena_) {
#if !defined(_WIN32)
        (void)munmap(arena_, arena_size_);
#else
        delete[] arena_;
#endif
        arena_ = nullptr;
        arena_size_ = 0;
    }
    state_.reset();
    gu_idx_.clear();
    down_idx_.clear();
    rad_.reset();
}

bool RadExpertSource::open(std::shared_ptr<strata::artifact::RadWeightSource> rad,
                           int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                           std::string& err) {
    close();
    if (!rad) { err = "RadExpertSource: null RadWeightSource"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    rad_ = std::move(rad);
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    gu_bytes_ = strata::kernels::rad_expert_gu_bytes(n_embd, n_ff);
    down_bytes_ = strata::kernels::rad_expert_down_bytes(n_embd, n_ff);
    slab_bytes_ = gu_bytes_ + down_bytes_;

    const size_t total_exp = static_cast<size_t>(n_layers) * static_cast<size_t>(n_expert);
    gu_idx_.assign(total_exp, UINT64_MAX);
    down_idx_.assign(total_exp, UINT64_MAX);

    const auto& rf = rad_->file();
    for (int64_t l = 0; l < n_layers; ++l) {
        const std::string p_gu = "blk." + std::to_string(l) + ".ffn_gate_up_exps.";
        const std::string p_dn = "blk." + std::to_string(l) + ".ffn_down_exps.";
        for (int64_t e = 0; e < n_expert; ++e) {
            const size_t flat = static_cast<size_t>(l * n_expert + e);
            auto e_gu = rf.find_entry(p_gu + std::to_string(e) + ".weight");
            auto e_dn = rf.find_entry(p_dn + std::to_string(e) + ".weight");
            if (!e_gu || !e_dn) {
                err = "RadExpertSource: missing expert (" + std::to_string(l) + "," + std::to_string(e) + ")";
                close();
                return false;
            }
            gu_idx_[flat] = e_gu->dir_index;
            down_idx_[flat] = e_dn->dir_index;
        }
    }

    arena_size_ = total_exp * static_cast<size_t>(slab_bytes_);
    const char* pin_env = std::getenv("STRATA_RAD_PIN_ARENA");
    const bool want_pin = (pin_env == nullptr || std::atoi(pin_env) != 0) && !arena_no_register();

    dev_slices_.assign(static_cast<size_t>(n_layers), nullptr);
    registered_slices_ = 0;
    if (want_pin) {
        std::vector<uint64_t> bounds(static_cast<size_t>(n_layers) + 1u);
        const uint64_t layer_bytes = static_cast<uint64_t>(n_expert) * slab_bytes_;
        for (int64_t l = 0; l <= n_layers; ++l) bounds[static_cast<size_t>(l)] = static_cast<uint64_t>(l) * layer_bytes;
        pinned_arena_ = std::make_unique<PinnedArena>(arena_size_, bounds);
        if (pinned_arena_->valid()) {
            arena_ = pinned_arena_->data();
            if (pinned_arena_->registered_bytes >= arena_size_) {
                registered_slices_ = n_layers;
            } else {
                registered_slices_ = std::min<int64_t>(
                    n_layers, static_cast<int64_t>(pinned_arena_->registered_bytes / layer_bytes));
            }
#if defined(STRATA_USE_HIP) || defined(STRATA_HAS_CUDA)
            const char* pcie_env = std::getenv("STRATA_RAD_PCIE_ALIAS");
            const bool want_pcie_alias = (pcie_env != nullptr && std::atoi(pcie_env) != 0);
            if (want_pcie_alias && registered_slices_ > 0) {
                if (pinned_arena_->registered_slices == 0) {
                    // Whole arena registered in one shot: single device alias covers all layers.
                    void* alias = nullptr;
                    if (cudaHostGetDevicePointer(&alias, arena_, 0) == cudaSuccess && alias != nullptr) {
                        const uint8_t* dev_base = static_cast<const uint8_t*>(alias);
                        for (int64_t l = 0; l < registered_slices_; ++l) {
                            dev_slices_[static_cast<size_t>(l)] = dev_base + bounds[static_cast<size_t>(l)];
                        }
                    }
                } else {
                    for (int64_t l = 0; l < registered_slices_; ++l) {
                        void* alias = nullptr;
                        void* slice_ptr = arena_ + bounds[static_cast<size_t>(l)];
                        if (cudaHostGetDevicePointer(&alias, slice_ptr, 0) == cudaSuccess && alias != nullptr) {
                            dev_slices_[static_cast<size_t>(l)] = static_cast<const uint8_t*>(alias);
                        }
                    }
                }
            }
#endif
        } else {
            pinned_arena_.reset();
        }
    }
    if (!arena_) {
#if !defined(_WIN32)
        void* mem = mmap(nullptr, arena_size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            err = "RadExpertSource: mmap anonymous arena failed";
            close();
            return false;
        }
        arena_ = static_cast<uint8_t*>(mem);
#else
        arena_ = new uint8_t[arena_size_];
#endif
    }

    state_.reset(new std::atomic<uint8_t>[total_exp]);
    for (size_t i = 0; i < total_exp; ++i) state_[i].store(0u, std::memory_order_relaxed);

    // Parallel pre-repack across CPU cores eliminates the 7s single-threaded chunk-1 setup stall
    // and the 13.8s single-threaded pre-fill stall.
    const char* pre_env = std::getenv("STRATA_RAD_PREPACK");
    const bool want_prepack = (pre_env == nullptr || std::atoi(pre_env) != 0);
    if (want_prepack) {
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const unsigned n_thr = std::min<unsigned>(8u, hw);
        std::atomic<size_t> next_idx{0};
        std::atomic<bool> failed{false};
        std::string first_err;
        std::mutex err_mu;
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        for (unsigned t = 0; t < n_thr; ++t) {
            workers.emplace_back([&]() {
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t flat = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (flat >= total_exp) break;
                    try {
                        uint8_t* dst = arena_ + flat * static_cast<size_t>(slab_bytes_);
                        pack_trellis_matrix_into(*rad_, gu_idx_[flat], dst, gu_bytes_);
                        pack_trellis_matrix_into(*rad_, down_idx_[flat], dst + gu_bytes_, down_bytes_);
                        state_[flat].store(2u, std::memory_order_release);
                    } catch (const std::exception& ex) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true)) first_err = ex.what();
                        break;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        if (failed.load()) {
            err = first_err;
            close();
            return false;
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int64_t mapped_cnt = 0;
    for (const uint8_t* p : dev_slices_) {
        if (p != nullptr) ++mapped_cnt;
    }
    std::fprintf(stderr,
                 "strata generate: .rad expert arena ready (%.2f GiB, pinned=%lld/%lld layers, "
                 "device_alias=%lld, prepack=%s, %.2f s)\n",
                 static_cast<double>(arena_size_) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<long long>(registered_slices_), static_cast<long long>(n_layers_),
                 static_cast<long long>(mapped_cnt), want_prepack ? "on" : "lazy", secs);
    return true;
}

bool RadExpertSource::pinned(int64_t layer, int64_t expert) const {
    return layer >= 0 && layer < registered_slices_ && expert >= 0 && expert < n_expert_;
}

const uint8_t* RadExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= static_cast<int64_t>(dev_slices_.size()) || expert < 0 || expert >= n_expert_) {
        return nullptr;
    }
    const uint8_t* base = dev_slices_[static_cast<size_t>(layer)];
    return base ? (base + static_cast<size_t>(expert) * static_cast<size_t>(slab_bytes_)) : nullptr;
}

bool RadExpertSource::pcie_layer(int64_t layer) const {
    return layer >= 0 && layer < static_cast<int64_t>(dev_slices_.size()) &&
           dev_slices_[static_cast<size_t>(layer)] != nullptr;
}

uint64_t RadExpertSource::blob_bytes(int64_t) const { return slab_bytes_; }

void RadExpertSource::ensure_repacked(int64_t layer, int64_t expert) {
    const size_t flat = static_cast<size_t>(layer * n_expert_ + expert);
    if (state_[flat].load(std::memory_order_acquire) == 2u) return;
    uint8_t expected = 0u;
    if (state_[flat].compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
        uint8_t* dst = arena_ + flat * static_cast<size_t>(slab_bytes_);
        pack_trellis_matrix_into(*rad_, gu_idx_[flat], dst, gu_bytes_);
        pack_trellis_matrix_into(*rad_, down_idx_[flat], dst + gu_bytes_, down_bytes_);
        state_[flat].store(2u, std::memory_order_release);
    } else {
        while (state_[flat].load(std::memory_order_acquire) != 2u) {
            std::this_thread::yield();
        }
    }
}

const uint8_t* RadExpertSource::blob(int64_t layer, int64_t expert) {
    ensure_repacked(layer, expert);
    reads_.fetch_add(1, std::memory_order_relaxed);
    const size_t flat = static_cast<size_t>(layer * n_expert_ + expert);
    return arena_ + flat * static_cast<size_t>(slab_bytes_);
}

bool RadExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* src = blob(layer, expert);
    std::memcpy(dst, src, static_cast<size_t>(slab_bytes_));
    return true;
}

}  // namespace strata::core
