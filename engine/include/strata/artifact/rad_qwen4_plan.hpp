// include/strata/artifact/rad_qwen4_plan.hpp — Qwen4-35B-A3B .rad GPU upload & VRAM budget planner.
//
// Maps every entry of a Qwen4-35B-A3B .rad container (e.g. Radiance IQ4R-V4) to its runtime role:
//   - Trunk (resident in VRAM): embed, norms, attention, SSM/GDN, shared experts, HC, lm_head
//   - Routed MoE experts (layers 0..39, 256 experts/layer): pooled in remaining VRAM after reserve
//   - MTP draft layer (blk.40 / mtp.*)
//   - Vision (v.blk.*): excluded from text VRAM budget (elastic / CPU reader)
//   - FP8 engram (blk.1.ple_ngram.weight): ALWAYS excluded (owner uses BF16 engram on NVMe)
//
// Also accounts for the EXACT repacked GPU byte size (dropping the redundant 64 KiB trellis LUT
// plane per narrow-MAD tensor — 1.28 GiB saved on IQ4R-V4!) so VRAM planning at 2,048 MiB reserve
// matches reality before allocating a single GPU byte.
#pragma once

#include "strata/artifact/rad_source.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

namespace strata::artifact {

enum class Qwen4RadBucket : uint8_t {
    Trunk = 0,
    ExpertGateUp = 1,
    ExpertDown = 2,
    Mtp = 3,
    Vision = 4,
    EngramSkipped = 5,
    Unknown = 6,
};

struct Qwen4RadBudget {
    uint64_t trunk_raw_bytes = 0;
    uint64_t trunk_gpu_bytes = 0;
    uint64_t experts_raw_bytes = 0;
    uint64_t experts_gpu_bytes = 0;     // repacked tiles + f32 row/col scales, 0 LUT bytes
    uint64_t mtp_raw_bytes = 0;
    uint64_t mtp_gpu_bytes = 0;
    uint64_t vision_bytes = 0;
    uint64_t engram_skipped_bytes = 0;
    uint64_t dropped_lut_bytes = 0;     // redundant 64 KiB trellis LUTs dropped on MAD repack
    uint64_t trunk_count = 0;
    uint64_t expert_gate_up_count = 0;
    uint64_t expert_down_count = 0;
    uint64_t mtp_count = 0;
    uint64_t vision_count = 0;
    uint64_t engram_count = 0;
    uint64_t unknown_count = 0;

    // Derived RX 6800 (or any card) residency estimate at explicit VRAM reserve.
    uint64_t card_vram_bytes = 16ULL << 30;
    uint64_t reserve_bytes = 2048ULL << 20;
    uint64_t kv_bytes = 512ULL << 20;       // --kv nvfp4 --kv-resident 32768 estimate
    uint64_t scratch_bytes = 512ULL << 20;  // activations / staging estimate
    uint64_t experts_vram_budget = 0;
    uint64_t expert_pair_avg_bytes = 0;
    uint64_t estimated_resident_experts = 0;
    uint64_t total_expert_pairs = 0;        // layers 0..39 (min(gate_up, down))
};

inline Qwen4RadBucket classify_qwen4_rad_entry(std::string_view name) noexcept {
    if (is_engram_entry_name(name)) return Qwen4RadBucket::EngramSkipped;
    if (is_vision_entry_name(name)) return Qwen4RadBucket::Vision;
    if (name.substr(0, 4) == "mtp." || name.substr(0, 7) == "blk.40.") return Qwen4RadBucket::Mtp;
    if (name.find("ffn_gate_up_exps.") != std::string_view::npos) return Qwen4RadBucket::ExpertGateUp;
    if (name.find("ffn_down_exps.") != std::string_view::npos) return Qwen4RadBucket::ExpertDown;
    if (name.substr(0, 4) == "blk." || name.substr(0, 7) == "output_" ||
        name == "token_embd.weight" || name == "output.weight") {
        return Qwen4RadBucket::Trunk;
    }
    return Qwen4RadBucket::Unknown;
}

inline uint64_t entry_total_plane_bytes(const strata::rad::EntryView& e) noexcept {
    uint64_t sum = 0;
    const auto& enc = e.encoding();
    for (int32_t p = 0; p < enc.n_planes; ++p) sum += e.plane(static_cast<uint32_t>(p)).bytes;
    return sum;
}

inline uint64_t trellis_repacked_gpu_bytes(const RadTrellisDesc& td) noexcept {
    const uint64_t nrt = static_cast<uint64_t>(td.rows / 16);
    const uint64_t nkb = static_cast<uint64_t>(td.cols / 128);
    const uint64_t unit_b = nrt * nkb * strata::quant::iqr_mad::unit_bytes(td.bits);
    const uint64_t scale_b = td.has_col_scale
        ? (static_cast<uint64_t>(td.rows) * sizeof(float) + nkb * sizeof(float))
        : (static_cast<uint64_t>(td.rows) * nkb * sizeof(uint16_t));
    return unit_b + scale_b;
}

inline Qwen4RadBudget build_qwen4_rad_budget(const RadWeightSource& src,
                                             uint64_t card_vram_bytes = 16ULL << 30,
                                             uint64_t reserve_bytes = 2048ULL << 20,
                                             uint64_t kv_bytes = 512ULL << 20,
                                             uint64_t scratch_bytes = 512ULL << 20) {
    Qwen4RadBudget b{};
    b.card_vram_bytes = card_vram_bytes;
    b.reserve_bytes = reserve_bytes;
    b.kv_bytes = kv_bytes;
    b.scratch_bytes = scratch_bytes;

    const auto& f = src.file();
    for (uint64_t i = 0; i < f.entry_count(); ++i) {
        const auto e = f.entry(i);
        const Qwen4RadBucket bk = classify_qwen4_rad_entry(e.name);
        const uint64_t raw = entry_total_plane_bytes(e);
        RadTrellisDesc td{};
        const RadEntryRole role = src.classify(i, &td);
        const uint64_t gpu = (role == RadEntryRole::TrellisMadIqr) ? trellis_repacked_gpu_bytes(td) : raw;
        if (role == RadEntryRole::TrellisMadIqr) {
            const auto& enc = e.encoding();
            const RadEncPlane* tp = rad_enc_plane(&enc, "trellis");
            if (tp) b.dropped_lut_bytes += e.plane(static_cast<uint32_t>(tp - enc.plane)).bytes;
        }
        switch (bk) {
            case Qwen4RadBucket::Trunk:
                b.trunk_raw_bytes += raw;
                b.trunk_gpu_bytes += gpu;
                ++b.trunk_count;
                break;
            case Qwen4RadBucket::ExpertGateUp:
                b.experts_raw_bytes += raw;
                b.experts_gpu_bytes += gpu;
                ++b.expert_gate_up_count;
                break;
            case Qwen4RadBucket::ExpertDown:
                b.experts_raw_bytes += raw;
                b.experts_gpu_bytes += gpu;
                ++b.expert_down_count;
                break;
            case Qwen4RadBucket::Mtp:
                b.mtp_raw_bytes += raw;
                b.mtp_gpu_bytes += gpu;
                ++b.mtp_count;
                break;
            case Qwen4RadBucket::Vision:
                b.vision_bytes += raw;
                ++b.vision_count;
                break;
            case Qwen4RadBucket::EngramSkipped:
                b.engram_skipped_bytes += raw;
                ++b.engram_count;
                break;
            case Qwen4RadBucket::Unknown:
                ++b.unknown_count;
                break;
        }
    }

    b.total_expert_pairs = std::min(b.expert_gate_up_count, b.expert_down_count);
    const uint64_t fixed = b.trunk_gpu_bytes + b.reserve_bytes + b.kv_bytes + b.scratch_bytes;
    b.experts_vram_budget = (b.card_vram_bytes > fixed) ? (b.card_vram_bytes - fixed) : 0;
    if (b.total_expert_pairs > 0) {
        b.expert_pair_avg_bytes = b.experts_gpu_bytes / b.total_expert_pairs;
        b.estimated_resident_experts = (b.expert_pair_avg_bytes > 0)
            ? std::min(b.total_expert_pairs, b.experts_vram_budget / b.expert_pair_avg_bytes)
            : 0;
    }
    return b;
}

}  // namespace strata::artifact

