// include/strata/artifact/rad_source.hpp — Opt-in ModelSourceKind dispatch and .rad weight adapter.
//
// Bridges strata::rad::RadFile (Stage-1/2 container reader + reference dequant) with our RDNA2
// iqr_mad tile repack (quant/codecs/iqr_mad_rdna2.cuh) behind STRATA_MODEL_SOURCE=rad (default gguf).
//
// HARD CONSTRAINTS (owner 2026-12-30):
//   - Engram/PLE tables stay on NVMe (never system RAM, never pinned): validate_engram_policy()
//     refuses ple_io == "ram" and requires an external BF16 engram path (--ple-gguf).
//   - The pack's own FP8 engram plane (e.g. Qwen4 IQ4R-V4's 19.07 GiB fp8_e4m3 plane) is always
//     classified as EngramSkipped and never read or loaded.
//   - Zero change to default GGUF behavior when STRATA_MODEL_SOURCE is unset or "gguf".
#pragma once

#include "strata/artifact/rad_dequant.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "../../../../quant/codecs/iqr_mad_rdna2.cuh"
#include "../../../../quant/codecs/rad_affine_rdna2.cuh"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strata::artifact {

enum class ModelSourceKind : uint8_t {
    Gguf = 0,
    Rad = 1,
};

inline const char* model_source_kind_name(ModelSourceKind k) noexcept {
    switch (k) {
        case ModelSourceKind::Gguf: return "gguf";
        case ModelSourceKind::Rad:  return "rad";
    }
    return "unknown";
}

inline bool ends_with_ci(std::string_view s, std::string_view suffix) noexcept {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i])))
            return false;
    }
    return true;
}

// Resolves STRATA_MODEL_SOURCE (default "gguf"), or detects explicit "*.rad" input path.
// Sets *ok = false and *err on unknown STRATA_MODEL_SOURCE values.
inline ModelSourceKind parse_model_source(const char* env_val, std::string_view model_path,
                                          bool* ok = nullptr, std::string* err = nullptr) {
    if (ok) *ok = true;
    if (env_val && *env_val) {
        std::string v(env_val);
        for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (v == "gguf") return ModelSourceKind::Gguf;
        if (v == "rad") return ModelSourceKind::Rad;
        if (ok) *ok = false;
        if (err) *err = "unknown STRATA_MODEL_SOURCE='" + std::string(env_val) + "' (expected 'gguf' or 'rad')";
        return ModelSourceKind::Gguf;
    }
    if (ends_with_ci(model_path, ".rad")) return ModelSourceKind::Rad;
    return ModelSourceKind::Gguf;
}

inline ModelSourceKind parse_model_source_env(std::string_view model_path,
                                              bool* ok = nullptr, std::string* err = nullptr) {
    return parse_model_source(std::getenv("STRATA_MODEL_SOURCE"), model_path, ok, err);
}

// Hard policy guard for .rad runs: owner requires BF16 engram streamed from NVMe (no RAM, no pin).
inline bool validate_rad_engram_policy(std::string_view ple_gguf, std::string_view ple_io,
                                       bool no_ple, std::string* err) {
    if (no_ple || ple_gguf.empty()) {
        if (err) *err = ".rad Qwen4 requires --ple-gguf pointing to the external BF16 engram table on NVMe "
                        "(the pack's FP8 engram plane is skipped)";
        return false;
    }
    if (ple_io == "ram") {
        if (err) *err = "--ple-io ram is prohibited for .rad Qwen4: the BF16 engram must stream from NVMe "
                        "(use --ple-io direct; no RAM residency, no pinning)";
        return false;
    }
    if (ple_io != "direct" && ple_io != "mmap") {
        if (err) *err = "unsupported --ple-io '" + std::string(ple_io) + "' for .rad Qwen4 (use 'direct' or 'mmap')";
        return false;
    }
    return true;
}

enum class RadEntryRole : uint8_t {
    PlainOrAffine = 0,
    TrellisMadIqr = 1,
    EngramSkipped = 2,
    Vision = 3,
    Unsupported = 4,
};

struct RadTrellisDesc {
    uint64_t entry_index = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    uint32_t bits = 0;         // 3, 4, or 5
    uint32_t run_rows = 0;     // 128 or 256 (tcq_rows)
    uint32_t run_tiles = 0;    // run_rows / 16
    uint32_t fwht_n = 0;       // 128
    uint32_t mad_a = 0;
    uint32_t mad_b = 0;
    bool has_col_scale = false;  // true: f32[1x*] + scale.col[*x128]; false: bf16[1x128]
};

struct RadInventory {
    uint64_t total_entries = 0;
    uint64_t plain_or_affine = 0;
    uint64_t trellis_iqr = 0;
    uint64_t trellis_u3 = 0;
    uint64_t trellis_u4 = 0;
    uint64_t trellis_u5 = 0;
    uint64_t vision_entries = 0;
    uint64_t engram_skipped = 0;
    uint64_t engram_skipped_bytes = 0;
    uint64_t unsupported = 0;
};

struct RepackedTrellisTensor {
    RadTrellisDesc desc{};
    std::vector<uint8_t> units;       // [rows/16, cols/128, ND, 32] uint32_t dword-major
    std::vector<float> row_scale;     // [rows] when has_col_scale
    std::vector<float> col_scale;     // [cols/128] when has_col_scale
    std::vector<uint16_t> bf16_scale; // [rows * (cols/128)] when !has_col_scale
};

inline bool is_engram_entry_name(std::string_view name) noexcept {
    return name.find("ple_ngram") != std::string_view::npos ||
           name.find("per_layer_token_embd") != std::string_view::npos ||
           name.find("ngram_embd") != std::string_view::npos ||
           name.find("ple_token_embd") != std::string_view::npos ||
           name.find(".engram.") != std::string_view::npos;
}

inline bool is_vision_entry_name(std::string_view name) noexcept {
    return name.size() >= 2 && name.substr(0, 2) == "v.";
}

class RadWeightSource {
public:
    static std::unique_ptr<RadWeightSource> open(const std::string& path) {
        auto src = std::unique_ptr<RadWeightSource>(new RadWeightSource());
        src->file_ = strata::rad::RadFile::open(path);
        src->scan();
        return src;
    }

    const strata::rad::RadFile& file() const noexcept { return *file_; }
    const RadInventory& inventory() const noexcept { return inv_; }

    RadEntryRole classify(uint64_t idx, RadTrellisDesc* out_desc = nullptr) const {
        const auto e = file_->entry(idx);
        const RadEncoding& enc = e.encoding();
        if (is_engram_entry_name(e.name)) return RadEntryRole::EngramSkipped;
        if (is_vision_entry_name(e.name)) return RadEntryRole::Vision;
        if (rad_enc_is(&enc, "plain") || rad_enc_is(&enc, "affine")) return RadEntryRole::PlainOrAffine;
        if (rad_enc_is(&enc, "trellis")) {
            RadTrellisDesc td{};
            if (parse_trellis_desc(idx, e, &td)) {
                if (out_desc) *out_desc = td;
                return RadEntryRole::TrellisMadIqr;
            }
            return RadEntryRole::Unsupported;
        }
        return RadEntryRole::Unsupported;
    }

    // Repack one trellis entry from row-major .rad planes into iqr_mad [N/16, K/128, ND, 32] tiles.
    bool repack_trellis_entry(std::string_view name, RepackedTrellisTensor* out, std::string* err = nullptr) const {
        if (!out) return false;
        auto eo = file_->find_entry(std::string(name));
        if (!eo) {
            if (err) *err = "entry not found: " + std::string(name);
            return false;
        }
        return repack_trellis_entry(eo->dir_index, out, err);
    }

    bool repack_trellis_entry(uint64_t idx, RepackedTrellisTensor* out, std::string* err = nullptr) const {
        if (!out) return false;
        const auto e = file_->entry(idx);
        RadTrellisDesc td{};
        if (!parse_trellis_desc(idx, e, &td, err)) return false;

        const RadEncoding& enc = e.encoding();
        const RadEncPlane* cp = &enc.plane[0];
        const RadEncPlane* sp = rad_enc_plane(&enc, "scale");
        const RadEncPlane* cfp = rad_enc_plane(&enc, "scale.col");
        const int64_t crow = rad_enc_row_bytes(cp->dtype, td.cols);
        const int64_t nkb = td.cols / 128;
        const int64_t nrt = td.rows / 16;

        out->desc = td;
        out->units.resize((size_t)nrt * (size_t)nkb * strata::quant::iqr_mad::unit_bytes(td.bits));
        const uint8_t* codes = e.plane(0).data;
        bool ok = false;
        if (td.bits == 2u) ok = strata::quant::iqr_mad::repack_matrix<2u>(codes, crow, td.rows, td.cols, out->units.data());
        else if (td.bits == 3u) ok = strata::quant::iqr_mad::repack_matrix<3u>(codes, crow, td.rows, td.cols, out->units.data());
        else if (td.bits == 4u) ok = strata::quant::iqr_mad::repack_matrix<4u>(codes, crow, td.rows, td.cols, out->units.data());
        else if (td.bits == 5u) ok = strata::quant::iqr_mad::repack_matrix<5u>(codes, crow, td.rows, td.cols, out->units.data());
        else if (td.bits == 6u) ok = strata::quant::iqr_mad::repack_matrix<6u>(codes, crow, td.rows, td.cols, out->units.data());
        if (!ok) {
            if (err) *err = "repack_matrix failed for entry '" + std::string(e.name) + "'";
            return false;
        }

        const uint8_t* sdata = e.plane((uint32_t)(sp - enc.plane)).data;
        if (td.has_col_scale) {
            out->row_scale.resize((size_t)td.rows);
            std::memcpy(out->row_scale.data(), sdata, (size_t)td.rows * sizeof(float));
            out->col_scale.resize((size_t)nkb);
            const uint8_t* cfdata = e.plane((uint32_t)(cfp - enc.plane)).data;
            std::memcpy(out->col_scale.data(), cfdata, (size_t)nkb * sizeof(float));
            out->bf16_scale.clear();
        } else {
            out->bf16_scale.resize((size_t)td.rows * (size_t)nkb);
            std::memcpy(out->bf16_scale.data(), sdata, out->bf16_scale.size() * sizeof(uint16_t));
            out->row_scale.clear();
            out->col_scale.clear();
        }
        return true;
    }

    struct RadAffineInfo {
        bool is_quantized = false;
        strata::quant::rad_affine::RadAffineKind kind = strata::quant::rad_affine::RadAffineKind::Iq8r128;
        uint32_t bits = 0;
        int64_t rows = 0;
        int64_t cols = 0;
        bool has_fwht128 = false;
    };

    bool describe_affine_entry(uint64_t idx, RadAffineInfo* out) const {
        if (!out) return false;
        *out = RadAffineInfo{};
        const auto e = file_->entry(idx);
        const RadEncoding& enc = e.encoding();
        if (enc.n_planes == 0) return false;
        if (rad_enc_plane(&enc, "trellis") != nullptr) return false;
        e.view(&out->rows, &out->cols);
        out->has_fwht128 = (rad_enc_fwht(&enc) == 128);
        const RadEncPlane* cp = &enc.plane[0];
        const RadEncPlane* sp = rad_enc_plane(&enc, "scale");
        if (!sp) return true;  // plain FP tensor (bf16/f16/f32)
        const RadEncPlane* s2p = rad_enc_plane(&enc, "scale.1");
        const RadEncPlane* zp  = rad_enc_plane(&enc, "zero");
        const RadEncPlane* tbl = rad_enc_plane(&enc, "table");
        const RadEncPlane* grd = rad_enc_plane(&enc, "grid");
        int sg = 0;
        const int pb = strata::rad::packed_int_bits(cp->dtype, &sg);
        if (grd) {
            out->is_quantized = true;
            out->bits = (pb > 0) ? static_cast<uint32_t>(pb) : 8u;
            out->kind = (out->bits == 12u) ? strata::quant::rad_affine::RadAffineKind::VecGrid12
                                           : strata::quant::rad_affine::RadAffineKind::VecGrid8;
            return true;
        }
        if (tbl && pb == 4 && !sg) {
            out->is_quantized = true;
            out->bits = 4u;
            out->kind = strata::quant::rad_affine::RadAffineKind::ScalarLut4;
            return true;
        }
        if (cp->dtype == RAD_I8) {
            out->is_quantized = true;
            out->bits = 8u;
            out->kind = (s2p != nullptr) ? strata::quant::rad_affine::RadAffineKind::Iq8r256
                                         : strata::quant::rad_affine::RadAffineKind::Iq8r128;
            return true;
        }
        if (pb >= 2 && pb <= 7) {
            out->is_quantized = true;
            out->bits = static_cast<uint32_t>(pb);
            out->kind = (!sg && zp != nullptr) ? strata::quant::rad_affine::RadAffineKind::AsymBit
                                               : strata::quant::rad_affine::RadAffineKind::SignedBit;
            return true;
        }
        if (cp->dtype == RAD_F8E4M3 || cp->dtype == RAD_F8E5M2 ||
            cp->dtype == RAD_BF16 || cp->dtype == RAD_F16 || cp->dtype == RAD_F32) {
            out->is_quantized = false;  // scaled FP8/FP16/BF16/F32 tiny control tensor (decode via rad_dequant)
            out->bits = static_cast<uint32_t>(rad_dtype_bits(cp->dtype));
            return true;
        }
        return false;
    }

private:
    RadWeightSource() = default;

    static bool parse_trellis_desc(uint64_t idx, const strata::rad::EntryView& e,
                                   RadTrellisDesc* out, std::string* err = nullptr) {
        auto fail = [&](const std::string& m) {
            if (err) *err = m + " (entry '" + std::string(e.name) + "')";
            return false;
        };
        const RadEncoding& enc = e.encoding();
        const RadEncPlane* cp = &enc.plane[0];
        const RadEncPlane* sp = rad_enc_plane(&enc, "scale");
        const RadEncPlane* s2p = rad_enc_plane(&enc, "scale.1");
        const RadEncPlane* tp = rad_enc_plane(&enc, "trellis");
        const RadEncPlane* madp = rad_enc_plane(&enc, "trellis.mad");
        const RadEncPlane* cfp = rad_enc_plane(&enc, "scale.col");
        if (!sp || !tp || !madp || s2p) return fail("unsupported trellis plane set (requires trellis.mad, no scale.1)");
        int sg = 0;
        const int bits = (strata::rad::packed_int_bits(cp->dtype, &sg) > 0 && !sg) ? rad_dtype_bits(cp->dtype) : 0;
        if (bits < 2 || bits > 6) return fail("unsupported trellis bit width (expected u2..u6)");
        if (tp->extent[0] != 65536 || tp->block[1] != 1) return fail("unsupported trellis state count or rb != 1");
        if (tp->block[0] <= 0 || (tp->block[0] % 16) != 0) return fail("trellis run_rows not a multiple of 16");
        const int64_t run_tiles = tp->block[0] / 16;
        if ((run_tiles & (run_tiles - 1)) != 0) return fail("trellis run_tiles is not a power of 2");
        const int64_t fw = rad_enc_fwht(&enc);
        if (fw != 128) return fail("unsupported trellis transform (expected fwht128)");

        int64_t rows = 0, cols = 0;
        e.view(&rows, &cols);
        if (rows <= 0 || cols <= 0 || (rows % 16) != 0 || (cols % 128) != 0)
            return fail("trellis shape not aligned to 16x128");

        const bool has_col = (cfp != nullptr);
        if (has_col) {
            if (sp->dtype != RAD_F32 || sp->block[0] != 1 || sp->block[1] != 0)
                return fail("expected f32[1x*] scale with scale.col");
            if (cfp->dtype != RAD_F32 || cfp->block[0] != 0 || cfp->block[1] != 128)
                return fail("expected f32[*x128] scale.col");
        } else {
            if (sp->dtype != RAD_BF16 || sp->block[0] != 1 || sp->block[1] != 128)
                return fail("expected bf16[1x128] scale without scale.col");
        }

        const uint32_t* mad = reinterpret_cast<const uint32_t*>(e.plane((uint32_t)(madp - enc.plane)).data);
        out->entry_index = idx;
        out->rows = rows;
        out->cols = cols;
        out->bits = static_cast<uint32_t>(bits);
        out->run_rows = static_cast<uint32_t>(tp->block[0]);
        out->run_tiles = static_cast<uint32_t>(run_tiles);
        out->fwht_n = static_cast<uint32_t>(fw);
        out->mad_a = mad[0];
        out->mad_b = mad[1];
        out->has_col_scale = has_col;
        return true;
    }

    void scan() {
        inv_ = RadInventory{};
        inv_.total_entries = file_->entry_count();
        for (uint64_t i = 0; i < inv_.total_entries; ++i) {
            RadTrellisDesc td{};
            const RadEntryRole role = classify(i, &td);
            switch (role) {
                case RadEntryRole::PlainOrAffine: ++inv_.plain_or_affine; break;
                case RadEntryRole::TrellisMadIqr:
                    ++inv_.trellis_iqr;
                    if (td.bits == 3u) ++inv_.trellis_u3;
                    else if (td.bits == 4u) ++inv_.trellis_u4;
                    else if (td.bits == 5u) ++inv_.trellis_u5;
                    break;
                case RadEntryRole::Vision: ++inv_.vision_entries; break;
                case RadEntryRole::EngramSkipped: {
                    ++inv_.engram_skipped;
                    const auto e = file_->entry(i);
                    for (int32_t p = 0; p < e.encoding().n_planes; ++p)
                        inv_.engram_skipped_bytes += e.plane(static_cast<uint32_t>(p)).bytes;
                    break;
                }
                case RadEntryRole::Unsupported: ++inv_.unsupported; break;
            }
        }
    }

    std::unique_ptr<strata::rad::RadFile> file_;
    RadInventory inv_{};
};

}  // namespace strata::artifact
