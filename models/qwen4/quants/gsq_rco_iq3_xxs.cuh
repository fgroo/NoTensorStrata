// models/qwen4/quants/gsq_rco_iq3_xxs.cuh — Tier-2 slot: GSQ-RCO IQ3_XXS (tag gsq3xxs).
//
// Manifest status `tested` ("converted, loaded & served in dev; no quality/gate run yet",
// terminal/strata_control/manifests/q40.py:247,258). STATE: rides-shared — same EXPDEC expert
// block as unsloth_iq3_xxs.cuh; the pack's Q4_K/IQ1_M slices take the default kernels (per-slice
// census: docs/guides/OPTIMIZED-QUANTS.md). Nothing includes this file: Tier-2 dispatch is
// designed but unwired (dispatch_stats.hpp:141 missing_tier2 hint names this path). Not in any
// build graph. Per-quant detail: models/qwen4/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; the GSQ-RCO shard's name also ends in IQ3_XXS —
// tag match must stay exact (launcher pick_q40_quant disambiguation, terminal/bin/notstrata:555).
#pragma once

// ---- the files that implement this path ----
#include "../../../engine/src/kernels/cuda/iq_kernels_internal.hpp"
//   STRATA_GU_FMTS :248 / STRATA_D_FMTS :257 / STRATA_MMVQ_FMTS :264
// EXPDEC TU (provenance, not includeable here): engine/src/kernels/cuda/iq_kernels.cu
// Serving preset: terminal/serve/strata-qwen4.json; tag resolution terminal/bin/notstrata:1409.

// ---- env defaults (DOCUMENTATION ONLY; serving contract = launcher, terminal/bin/notstrata:1847) ----
//   Identical q40 block as unsloth_iq3_xxs.cuh (STRATA_EXPDEC=1 R=2 MINB=2 DOWN=1 DR=4 DRB=0,
//   STRATA_EXPDEC_GSW_KQ=1, STRATA_W32_FDOT2=1, ...); STRATA_EXPDEC=0 disables.

// ---- codec presence (static table; EXPDEC slices vs default-kernel slices) ----
//   EXPDEC takes: IQ3_S 21, IQ2_S 22, IQ3_XXS 18, IQ2_XXS 16, IQ2_XS 17 (this pack's IQ slices)
//   Default kernels take: Q4_K 12 and IQ1_M 29 slices (EXPDEC never takes 19/29, iq_kernels.cu:329)
//   Experts 11.285 GiB = 2.936 bpw: IQ3_S 62.8% / IQ2_S 12.6% / IQ3_XXS 8.5% / IQ2_XXS 6.3% /
//   IQ2_XS 5.1% / Q4_K 3.7% / IQ1_M 1.0% (census header, docs/guides/OPTIMIZED-QUANTS.md).
