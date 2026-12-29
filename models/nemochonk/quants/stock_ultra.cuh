// models/nemochonk/quants/stock_ultra.cuh — Tier-2 slot: the stock Ultra .strata pack.
//
// Include-hub for the served baseline (recipe `stock`, pack NemoChonk-Nano-95B-A7B-Ultra.strata,
// served by terminal/serve/strata-nemochonk.json). Nothing includes this file: Tier-2 dispatch is
// designed but unwired (engine/include/strata/core/dispatch_stats.hpp:141 names this exact path as
// the missing_tier2 hint). Not in any build graph — no target compiles it (verified: no cmake glob
// reaches models/*/quants/). Per-quant detail: models/nemochonk/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1 (quant/kernels/arch/<arch>/) and Tier 0 (quant/kernels/generic/)
// fallbacks intact; trust recipe_id from the GGUF fingerprinter, never the filename.
#pragma once

// ---- the files that implement this path (paths relative to this file) ----
// .strata v3.1 codec decoders: S2_E8P / S3_K / S4_K / S6_K / S8_K / MXFP4 (checked against the
// pack's Section 5 golden vectors).
#include "../runtime/nemochonk_codec.cuh"
// Runtime kernels the codec feeds: codec decode to BF16 (+ inverse FWHT128), embedding gather,
// codec-aware routed expert path (~2.2k ln).
#include "../runtime/nemochonk_kernels.hpp"
// Engine side of the same runtime (Multi-SM roofline kernels; DP4A K-quant for Q4_K/Q5_K/Q6_K/
// Q3_K/Q8_0) — compiled into strata-nemochonk via engine/src/nemochonk/hip/CMakeLists.txt
// (nemochonk_core). These are engine TUs, listed for provenance, not includeable from here:
//   engine/src/nemochonk/nemochonk_kernels.cu
//   engine/src/nemochonk/nemochonk_kquant_kernels.cu

// ---- env defaults (DOCUMENTATION ONLY; the defaults live in models/nemochonk/model.json and the
//      launcher — the serving contract is not moved here) ----
//   STRATA_NEMOCHONK_ADMIT_MARGIN   = 1.15     (model.json default_flags)
//   STRATA_NEMOCHONK_CPU_INT8       = false    (model.json)
//   STRATA_NEMOCHONK_CPU_MAX_PINNED = 6        (model.json)
//   STRATA_NEMOCHONK_DRAFT_CUTOFF   = 0.2      (model.json)
//   Engine binary: strata-nemochonk; presets: strata-nemochonk{,-512k,-1m}.json

// ---- codec presence (static table; this pack's tensor codecs) ----
//   S2_E8P   .strata codec   decoded by nemochonk_codec.cuh
//   S3_K     .strata 3.1875 bpw  decoded by nemochonk_codec.cuh (+ trunk kernels via qsub_trunk)
//   S4_K     .strata 4.1875 bpw  decoded by nemochonk_codec.cuh (+ trunk kernels via qsub_trunk)
//   S6_K     .strata codec       decoded by nemochonk_codec.cuh
//   S8_K     .strata codec       decoded by nemochonk_codec.cuh (trunk default; INT8 TC prefill pp_trunk)
//   MXFP4    .strata 4.25 bpw    decoded by nemochonk_codec.cuh (+ trunk kernels via qsub_trunk;
//                                packed by tools/repack_nemochonk_trunk.py — see stock_mxfp4.cuh)
//   GGUF types are NOT part of this pack: they live in nemochonk_gguf_iq.hpp (gsq_rco_iq3_xxs.cuh).
