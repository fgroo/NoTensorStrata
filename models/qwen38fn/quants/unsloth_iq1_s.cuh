// models/qwen38fn/quants/unsloth_iq1_s.cuh — Tier-2 slot: UD-IQ1_S (the served q38 pack).
//
// Served by terminal/serve/strata-qwen38fn.json (:18 model shards, :19 pack qwen38fn-iq1s, :51
// mtp-q2_0 drafter pack). STATE: rides-shared, PARTIAL — the dense IQ1_S path is fork-verified
// (Split<19> decode-once in the shared file); the 2-bit expert tensors (16/22 + Q2_0(42) downs)
// run upstream-inherited instantiations the fork verified unchanged. Nothing includes this file:
// Tier-2 dispatch is designed but unwired (dispatch_stats.hpp:141 missing_tier2 hint names this
// path). Not in any build graph. Per-quant detail: models/qwen38fn/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; trust recipe_id from the fingerprinter.
#pragma once

// ---- the files that implement this path ----
// Shared format lists (type 19 present in all three):
#include "../../../engine/src/kernels/cuda/iq_kernels_internal.hpp"
//   STRATA_GU_FMTS :248 / STRATA_D_FMTS :257 / STRATA_MMVQ_FMTS :264
// Split<19> decode-once dot (provenance, .cu TU): engine/src/kernels/cuda/iq_kernels.cu:330-331
// Geometry: engine/include/strata/core/geometries/flash_next.hpp (2560 x 640, kGeometryName :8)
// Family engine sources (the split rehome destinations; engine/src/split/src/* are forwarding
// shims — e.g. engine/src/split/src/hc.cuh:1):
#include "../split/src/fnx_hc.cuh"
//   The dense hyper-connection side is Q8_0 by default (fnx_hc.cuh:2: "The Q8_0 mixes run on int8
//   activations with dp4a").

// ---- env defaults (DOCUMENTATION ONLY; q38 gets NO EXPDEC default) ----
//   The launcher's EXPDEC env block is q40-only (terminal/bin/notstrata:1847); the gfx1030
//   arch-defaults table does not set STRATA_EXPDEC either (engine/src/core/arch_defaults.cpp:19-44;
//   only gfx12 does, :81). EXPDEC never takes type 19 (iq_kernels.cu:329) — an enablement
//   candidate at this geometry, not a shipped default.
//   Family env (models/qwen38fn/model.json): STRATA_QUANT_B6_MMVQ_ROWS=1,
//   STRATA_DFLASH2_SPEC_PCUM=1, STRATA_MOE_LOOKUP_CAP_T=3, STRATA_MOE_PREFILL_EQUAL=0.

// ---- codec presence (static table) ----
//   IQ1_S  19  dense side — fork Split<19> kernels (shared iq_kernels.cu)
//   IQ2_XXS 16 / IQ2_S 22   gate/up experts — inherited shared instantiations
//   Q2_0    42  down experts + the MTP drafter pack (pack/qwen38fn-mtp-q2_0)
//   Q8_0     8  the hc (hyper-connection) dense default (fnx_hc.cuh:2)
//   Gated: release gates 12-05 / 12-06 + 2026-12-24 NVMe user-path run (STATUS.md evidence row).
