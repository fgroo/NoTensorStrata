// models/glimmer15/quants/stock_fq4.cuh — Tier-2 slot: FQ4 / FQ4-hybrid (the served default).
//
// The family's own quant (not a fingerprinter GGUF recipe): the launcher resolves __GLIMMER_TARGET__
// to muse-glimmer15-int4/fq4-hybrid/target-hybrid.fq4.json (terminal/strata_control/model_state.py:117).
// STATE: DEDICATED — family-local kernels in models/glimmer15/src/ (~5.9k ln engine + headers).
// Nothing includes this file: Tier-2 dispatch is designed but unwired (dispatch_stats.hpp:141
// missing_tier2 hint names this path). Not in any build graph. Per-quant detail:
// models/glimmer15/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact. Include context: these headers are compiled inside
// the glimmer engine TU (models/glimmer15/src/glimmer_engine.cu includes them at :14-21 in this
// order); this hub is documentation — include order mirrors the engine's.
#pragma once

// ---- the files that implement this path (selection: glimmer_engine.cu:1086, T<=16, K%256==0) ----
#include "../src/glimmer_fq4_sdot4_q8_256.cuh"   // single-pass FQ4 sdot4 (q8_256 activations)
#include "../src/glimmer_int4_rdna2.cuh"         // INT4 RDNA2 kernels
#include "../src/glimmer_sdot4_prefill.cuh"      // sdot4 prefill path
#include "../src/glimmer_bf16_mmvf_rdna2.cuh"    // BF16xF32 MMVF drafter kernel (default ON)
#include "../src/glimmer_expdec_rdna2.cuh"       // EXPDEC QKVG + lm_head argmax
// Provenance (engine TU, not includeable here): models/glimmer15/src/glimmer_engine.cu
//   :1086 FQ4 selection; :1095 LDS-staged T=9..16 variant; :1363 Nemochonk roofline DP4A fallback
//   for all remaining GGUF types (IQ1_S/M, IQ2_XXS/XS, Q2_K, Q4_1, Q5_1, MXFP4).

// ---- env defaults (DOCUMENTATION ONLY; the defaults stay where they are read) ----
//   STRATA_GLIMMER_BF16_MMVF=0 disables the MMVF drafter kernel (default ON; glimmer_engine.cu:20)
//   STRATA_GLIMMER15_FQ4_T16_LDS / GLIMMER_FQ4_T16_LDS — the T=9..16 LDS-staged FQ4 kernel
//     (bitwise k_fq4_mmvq twin; glimmer_engine.cu:1095)
//   STRATA_GLIMMER_FQ4_FUSE (:87) / STRATA_GLIMMER_FQ4_SDOT4 (:111) / STRATA_GLIMMER_W8_SDOT4 (:119)
//   STRATA_GLIMMER_SDOT4_PREFILL (:103) / STRATA_GLIMMER_PREFILL_F16O (:131)
//   STRATA_GLIMMER_EXPDEC_QKVG (:71) / STRATA_GLIMMER_EXPDEC_ARGMAX (:79)

// ---- codec presence (static table) ----
//   FQ4        family codec (kGlimmerTypeFq4), K % 256 == 0, T 1..16 dedicated kernels
//   FQ4-hybrid target-hybrid.fq4.json pack layout (the served default)
//   other GGUF types -> nemochonk roofline DP4A fallback (glimmer_engine.cu:1363)
//   Tested: 64/64 stdio parity + exact greedy BF16-MMVF parity; FQ4-hybrid + DFlash2 measured
//   (docs/guides/OPTIMIZED-QUANTS.md glimmer row).
