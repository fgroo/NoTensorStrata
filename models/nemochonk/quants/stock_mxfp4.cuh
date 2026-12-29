// models/nemochonk/quants/stock_mxfp4.cuh — Tier-2 slot: the MXFP4-trunk variants.
//
// Covers BOTH MXFP4 trunk serves: the Ultra-trunk-MX preset (stock .strata pack repacked by
// models/nemochonk/runtime/tools/repack_nemochonk_trunk.py, served by
// terminal/serve/strata-nemochonk-trunk-mx.json) and the "mx" trunk of the GSQ-RCO IQ3_XXS GGUF
// preset (STRATA_NEMOCHONK_GGUF_TRUNK=mx). Recipe `stock` (the repacked .strata baseline); the
// GGUF sibling slot is gsq_rco_iq3_xxs.cuh. Nothing includes this file: Tier-2 dispatch is designed
// but unwired (dispatch_stats.hpp:141 missing_tier2 hint names this path). Not in any build graph.
// Per-quant detail: models/nemochonk/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact.
#pragma once

// ---- the files that implement this path ----
// INT8 tensor-core prefill GEMM for the S8_K trunk (sp-pp-trunk + M2 kGrpM=8 swizzle +
// Ampere 64x128x64 2-stage + zero-I2F); included first by the runtime kernel TU.
#include "../runtime/nemochonk_pp_trunk.cuh"
// Native sub-byte trunk QLin kernels for S4_K (4.1875 bpw) / S3_K (3.1875 bpw) / MXFP4 (4.25 bpw);
// included right after pp_trunk by the runtime kernel TU
// (models/nemochonk/runtime/nemochonk_kernels.cu:1310-1312).
#include "../runtime/nemochonk_qsub_trunk.cuh"
// Deterministic repacker (S8_K -> S4_K / S3_K / MXFP4, configs A/B/C; MXFP4 at :6):
//   models/nemochonk/runtime/tools/repack_nemochonk_trunk.py
// Trunk-encode picker (S8_K default, "mx"/"s4" opt-in): models/nemochonk/runtime/nemochonk_gguf_loader.inc:306
// MXFP4 host/CPU side: engine/src/nemochonk/nemochonk_cpu_mxfp4.{hpp,cpp} (+ _avx2 TU).
// e2m1 grid codec: quant/codecs/e2m1_rdna2.cuh (included by nemochonk_qsub_trunk.cuh:16-19).

// ---- env defaults (DOCUMENTATION ONLY; the default stays where it is read) ----
//   STRATA_NEMOCHONK_GGUF_TRUNK = unset (S8_K) | "mx" | "s4"  — nemochonk_gguf_loader.inc:306;
//     the -iq3xxs-mx-prior preset pins "mx" (strata-nemochonk-iq3xxs-mx-prior.json);
//     the -trunk-mx preset serves the repacked .strata pack (no env needed).
//   STRATA_NEMOCHONK_PP_DP4A = 0|1 — CUDA sm_61+ DP4A S8_K trunk prefill (nemochonk_arch.hpp:95; Pascal default true).
//   Both presets are EXPERIMENTAL: their own descriptions state the output differs from the stock
//   pack at token 0 and the quality is unscored.

// ---- codec presence (static table) ----
//   MXFP4   4.25 bpw trunk   qsub_trunk layout: nib[N][K/2] + ue8m0[N][K/32] (qsub_trunk.cuh:9)
//   S4_K    4.1875 bpw       qsub_trunk layout: q4 + fp16 D + u8x4 su (:6)
//   S3_K    3.1875 bpw       qsub_trunk layout: lo2 + hi1 + fp16 D + u8x4 su (:7)
//   S8_K    baseline trunk   pp_trunk (INT8 TC prefill); what every non-mx serve runs
//   Section 2 (priors), 3 (expert directory), 4 (routed expert slabs), 5 (golden vectors) and
//   tok_embeddings.weight are preserved verbatim by the repacker (repack_nemochonk_trunk.py:6-7).
