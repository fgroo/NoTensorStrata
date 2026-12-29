// models/inkling2mini/quants/gsq_rco_iq3_s.cuh — Tier-2 slot: GSQ-RCO-IQ3_S.
//
// Served through the launcher's substring picker (NOTENSOR_INKLING_MODEL=IQ3_S; the second measured
// pack beside UD-IQ1_S). STATE: DEDICATED — same per-quant kernel family as unsloth_iq1_s.cuh; the
// per-quant behavior is selected per expert desc / type word, not per pack. Nothing includes this
// file: Tier-2 dispatch is designed but unwired (dispatch_stats.hpp:141 missing_tier2 hint names
// this path). Not in any build graph. Per-quant detail: models/inkling2mini/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; trust recipe_id from the fingerprinter.
#pragma once

// ---- the files that implement this path ----
// IQ3_S (ggml 21) block decode — 110 B/256 (d, qs[64], qh[8], signs[32], scales[4]):
#include "../src/hip/ink_hip_iq_codecs.hip.h"     // IQ3_S decode at :58
#include "../src/hip/ink_hip_strixhalo_decode.hip.h" // grouped w13_situ :2303 / w2 :2506; Q8_G32 trunk
// NVIDIA twin tree (provenance, not included by the HIP backend):
//   models/inkling2mini/src/cuda/ink_moe_cuda.cuh (:1164/:1221/:1502/:1286; skip word :1156)

// ---- env defaults (DOCUMENTATION ONLY; defaults stay where they are read) ----
//   STRATA_INK_RDNA2_TRUNK_Q8=0 (alias STRATA_INKLING2MINI_RDNA2_TRUNK_Q8) disables the Q8_G32
//   trunk shadow (default ON with >= 1 GiB headroom; ink_hip_backend.hip.cpp:2253-2257).

// ---- codec presence (static table) ----
//   IQ3_S 21 dedicated decode (ink_hip_iq_codecs.hip.h:58) + the shared grouped MoE kernels
//   Measured: q8=0 plain decode 43.7; MoE PP 599.9 @2K / 513.8 @8K; trunk shadow 2K 49.3 (+29.4%)
//   — docs/guides/OPTIMIZED-QUANTS.md inkling rows.
