// models/qwen4/quants/unsloth_iq3_xxs.cuh — Tier-2 slot: UD-IQ3_XXS (tag iq3_xxs).
//
// The manifest-recommended, served-default quant (terminal/strata_control/manifests/q40.py:227).
// STATE: rides-shared — this family has NO family-local kernels; the whole serve path is the
// shared EXPDEC expert block in engine/src/kernels/cuda/iq_kernels.cu. Nothing includes this file:
// Tier-2 dispatch is designed but unwired (dispatch_stats.hpp:141 missing_tier2 hint names this
// path). Not in any build graph. Per-quant detail: models/qwen4/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1 (quant/kernels/arch/<arch>/) and Tier 0 fallbacks intact; trust
// recipe_id from the GGUF fingerprinter (tools/quant_recipe_fingerprint.py), never the filename.
#pragma once

// ---- the files that implement this path ----
// The EXPDEC block lives in a .cu TU (not includeable from a header); its internal format lists are:
#include "../../../engine/src/kernels/cuda/iq_kernels_internal.hpp"
//   STRATA_GU_FMTS :248 / STRATA_D_FMTS :257 / STRATA_MMVQ_FMTS :264 (type 18 in all three)
// The TU that defines the EXPDEC kernels and gates (provenance, not includeable here):
//   engine/src/kernels/cuda/iq_kernels.cu (:1967 block, :2438 down, :2571 down16, :3622 expdec_mode)
// The DFlash2 Q4_0 drafter GEMM table (provenance): engine/src/kernels/cuda/dflash2.cu:2314
// Serving preset: terminal/serve/strata-qwen4.json (pack placeholder __Q4PACK__ at :19); pack/trunk
// views are named per quant tag by the launcher (terminal/bin/notstrata:1409-1410).

// ---- env defaults (DOCUMENTATION ONLY; the serving contract is the LAUNCHER's, not moved here) ----
//   Set by terminal/bin/notstrata:1847, MODE=q40 only (a serving contract — q38/inkling get none):
//     STRATA_EXPDEC=1  STRATA_EXPDEC_R=2  STRATA_EXPDEC_MINB=2  STRATA_EXPDEC_DOWN=1
//     STRATA_EXPDEC_DR=4  STRATA_EXPDEC_DRB=0  STRATA_EXPDEC_GSW_KQ=1
//     STRATA_W32_FDOT2=1  STRATA_RDNA_KQ_GFX1030=1  STRATA_MULTI_BLOCK_ARGMAX=1
//     STRATA_ARGMAX_ROWS=1  STRATA_SPEC_PCUM_S1=0.20  STRATA_SH_STREAM=1
//   STRATA_VERIFY_DEVICE_HITS=1 on 16 GiB+ RDNA2 (:1835-1846).
//   The engine's gfx1030 arch-defaults table does NOT set STRATA_EXPDEC
//   (engine/src/core/arch_defaults.cpp:19-44; only the gfx12 table does, :81).
//   STRATA_EXPDEC=0 disables the EXPDEC kernels (engine reads the env at iq_kernels.cu:3622).

// ---- codec presence (static table; the shared lists this quant rides) ----
//   IQ3_XXS 18  in GU + D + MMVQ (iq_kernels_internal.hpp:248,257,264) — EXPDEC parameterized
//   pack census (UD-IQ3_XXS): the expert mix includes IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/IQ2_XS (EXPDEC
//   slices) + Q4_K/IQ1_M slices on the default kernels; EXPDEC never takes 19/29 (iq_kernels.cu:329).
