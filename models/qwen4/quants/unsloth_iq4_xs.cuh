// models/qwen4/quants/unsloth_iq4_xs.cuh — Tier-2 slot: UD-IQ4_XS (tag iq4_xs).
//
// Manifest status `tested` with measured_gate "reference calibration only"
// (terminal/strata_control/manifests/q40.py:307,318): EXPDEC XB=64 parameterized for IQ4_XS +
// Qwen4 stand-in refset; heavy RAM streaming on 16 GiB. NO serve/gate end-to-end run is recorded —
// flagged unproven end-to-end in docs/guides/OPTIMIZED-QUANTS.md (disagreement note 1). STATE:
// rides-shared. Nothing includes this file: Tier-2 dispatch is designed but unwired
// (dispatch_stats.hpp:141 missing_tier2 hint names this path). Not in any build graph.
// Per-quant detail: models/qwen4/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; trust recipe_id from the fingerprinter.
#pragma once

// ---- the files that implement this path ----
#include "../../../engine/src/kernels/cuda/iq_kernels_internal.hpp"
//   IQ4_XS is type 23: in STRATA_GU_FMTS :248, STRATA_D_FMTS :257, STRATA_MMVQ_FMTS :264.
// EXPDEC TU (provenance): engine/src/kernels/cuda/iq_kernels.cu (:1967 block; XB=64 geometry).
// Serving preset: terminal/serve/strata-qwen4.json; tag resolution terminal/bin/notstrata:1409.

// ---- env defaults (DOCUMENTATION ONLY; serving contract = launcher, terminal/bin/notstrata:1847) ----
//   Same q40 block as unsloth_iq3_xxs.cuh; STRATA_EXPDEC=0 disables.

// ---- codec presence (static table) ----
//   IQ4_XS 23  in GU + D + MMVQ — EXPDEC XB=64 parameterized (manifest kernel_coverage note)
//   End-to-end status: NOT gated; serve decision is the owner's (docs/guides/OPTIMIZED-QUANTS.md).
