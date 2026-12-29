// models/glimmer15/quants/unsloth_iq2_xxs.cuh — Tier-2 slot: IQ2_XXS (the optional alternate).
//
// Pack Muse-Glimmer-1.5-30B-IQ2_XXS.gguf (recipe `unsloth`
// observation in the README). Served as the optional alternate (faster still; kept out of the
// default until its quality gate runs — terminal/strata_control/model_state.py:116). STATE:
// DEDICATED. Nothing includes this file: Tier-2 dispatch is designed but unwired
// (dispatch_stats.hpp:141 missing_tier2 hint names this path). Not in any build graph.
// Per-quant detail: models/glimmer15/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; trust recipe_id from the fingerprinter.
#pragma once

// ---- the files that implement this path ----
// T<=8 path and T=9..16 single-pass twin (selection: glimmer_engine.cu:1280-1291):
#include "../src/glimmer_iq2xxs.cuh"     // IQ2_XXS (GGML 16) M=1..16 verify/decode kernel
#include "../src/glimmer_t16_rdna2.cuh"  // T=9..16 multi-row-per-warp IQ + FQ4 (1.25-1.38x, bdiff=0)
// Provenance (engine TU): models/glimmer15/src/glimmer_engine.cu:17,19 (includes), :1280-1291 (select).

// ---- env defaults (DOCUMENTATION ONLY; the defaults stay where they are read) ----
//   GLIMMER_T16_OFF=1 / STRATA_GLIMMER15_T16_OFF=1 disables the T16 kernel (glimmer_engine.cu:95)
//   GLIMMER_IQ2XXS_OFF=1 restores the iq_mmvq path (:1281)

// ---- codec presence (static table) ----
//   IQ2_XXS 16  T<=8 dedicated kernel + T=9..16 single-pass kernel
//   (FQ4 rides the same T16 file — see stock_fq4.cuh; IQ2_S/IQ3_S MMVQ live in
//    glimmer_iqs_mmvq.cuh behind GLIMMER_IQS_OFF, no served pack row — STATUS.md)
//   Measured serve: 10.93 GiB VRAM, 23.6 tok/s @15K (docs/guides/OPTIMIZED-QUANTS.md).
