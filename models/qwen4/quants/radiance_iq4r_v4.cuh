// models/qwen4/quants/radiance_iq4r_v4.cuh — Tier-2 slot: Qwen4-35B-A3B Radiance IQ4R-V4 (.rad).
//
// STATE: stage-2-codec-ready — CPU reference oracle (rad_dequant.hpp::decode_trellis_rows) and
// RDNA2 codec + zero-heap tile repack (quant/codecs/iqr_mad_rdna2.cuh) are verified bit-exact on
// the real pack (<pack.rad>). Not yet wired into strata-qwen4
// (awaiting owner go-ahead for Stage-2b ModelSourceKind::Rad loader wiring + Radiance HIP oracle).
//
// HARD CONSTRAINTS (owner 2026-12-30):
//   - Engram/PLE: use the owner's BF16 engram table streamed from NVMe (--ple-io direct/nvme).
//     NEVER load or pin the engram in system RAM; IGNORE the pack's 19.07 GiB FP8 engram plane.
//   - KV cache: use Strata's --kv nvfp4 (--kv-resident 32768), NOT Radiance's i4r/i6r KV.
//   - Reserve: 2048 MiB VRAM reserve on RX 6800 (gfx1030).
//   - Keep Tier 1 / Tier 0 GGUF paths intact; .rad dispatch sits behind STRATA_MODEL_SOURCE=rad
//     (default GGUF).
#pragma once

#include "../../../quant/codecs/iqr_mad_rdna2.cuh"

namespace strata::qwen4::quants::radiance_iq4r_v4 {

// Unique trellis encoding shapes observed across Qwen4-35B-A3B-Radiance-IQ4R-V4 (22,149 entries):
//   1. trellis:codes=u3[1x1],scale=f32[1x*],trellis=i8{65536x1},trellis.mad=u32{2x1},scale.col=f32[*x128]/fwht128
//      (e.g. blk.40.attn_k.weight 512x2048, T=256)
//   2. trellis:codes=u4[1x1],scale=bf16[1x128],trellis=i8{65536x1},trellis.mad=u32{2x1}/fwht128
//      (e.g. blk.40.attn_output.weight 2048x4096, T=256)
//   3. trellis:codes=u4[1x1],scale=f32[1x*],trellis=i8{65536x1},trellis.mad=u32{2x1},scale.col=f32[*x128]/fwht128
//      (e.g. blk.0.ffn_gate_up_exps.*.weight 1024x2048 T=128; blk.0.ffn_down_exps.*.weight 2048x512 T=256)
//   4. trellis:codes=u5[1x1],scale=f32[1x*],trellis=i8{65536x1},trellis.mad=u32{2x1},scale.col=f32[*x128]/fwht128
//      (e.g. blk.0.ssm_inz.weight 12288x2048, T=256)
//
// All 4 share: S=65536 (L=16), rb=1, fwht128, narrow MAD (a=0x00b5297b, b=0x2545f491).
// Non-trellis entries in the pack (affine i8/fp8_e4m3, bf16 norms/vision) decode through
// strata::rad::decode_rows in engine/include/strata/artifact/rad_dequant.hpp.

enum class ScaleMode : uint8_t {
    Bf16Block128 = 0,     // scale = bf16[1x128], no scale.col
    F32RowAndCol128 = 1,  // scale = f32[1x*], scale.col = f32[*x128]
};

struct TensorSpec {
    uint32_t bits;         // 3, 4, or 5
    uint32_t run_rows;     // tcq_rows: 128 (gate_up_exps) or 256 (down_exps, ssm_inz, attn)
    uint32_t fwht_n;       // 128 (unnormalised Sylvester Hadamard)
    ScaleMode scale_mode;
    uint32_t mad_a;
    uint32_t mad_b;
};

static constexpr TensorSpec kAttnK_U3 = {
    3u, 256u, 128u, ScaleMode::F32RowAndCol128,
    strata::quant::iqr_mad::kIqrV4MadA, strata::quant::iqr_mad::kIqrV4MadB
};
static constexpr TensorSpec kAttnOut_U4Bf16 = {
    4u, 256u, 128u, ScaleMode::Bf16Block128,
    strata::quant::iqr_mad::kIqrV4MadA, strata::quant::iqr_mad::kIqrV4MadB
};
static constexpr TensorSpec kMoeGateUp_U4 = {
    4u, 128u, 128u, ScaleMode::F32RowAndCol128,
    strata::quant::iqr_mad::kIqrV4MadA, strata::quant::iqr_mad::kIqrV4MadB
};
static constexpr TensorSpec kMoeDown_U4 = {
    4u, 256u, 128u, ScaleMode::F32RowAndCol128,
    strata::quant::iqr_mad::kIqrV4MadA, strata::quant::iqr_mad::kIqrV4MadB
};
static constexpr TensorSpec kSsmInz_U5 = {
    5u, 256u, 128u, ScaleMode::F32RowAndCol128,
    strata::quant::iqr_mad::kIqrV4MadA, strata::quant::iqr_mad::kIqrV4MadB
};

// Runtime activation note:
//   Because every trellis tensor carries /fwht128, the input activation vector for each 128-K
//   block must be rotated by the unnormalised Sylvester H_128 BEFORE int8 quantization (no 1/128
//   factor at runtime; the 1/128 factor is already folded into the stored scales in the .rad pack).

// Engram/PLE exclusion rule:
//   The pack's 19.07 GiB FP8 engram plane (plus its 2 B scale) is skipped at open time;
//   strata-qwen4 binds its own BF16 engram table on NVMe (never system RAM, never pinned).

}  // namespace strata::qwen4::quants::radiance_iq4r_v4

