// models/nemochonk/quants/gsq_rco_iq3_xxs.cuh — Tier-2 slot: GSQ-RCO IQ3_XXS GGUF.
//
// Include-hub for the family's dedicated GGUF-IQ runtime (pack
// NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf, served through the EXPERIMENTAL
// strata-nemochonk-iq3xxs-mx-prior preset; recipe `gsq_rco` per the GGUF fingerprinter). Nothing
// includes this file: Tier-2 dispatch is designed but unwired (dispatch_stats.hpp:141 missing_tier2
// hint names this path). Not in any build graph. Per-quant detail: models/nemochonk/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; trust recipe_id from the fingerprinter.
#pragma once

// ---- the files that implement this path ----
// Host + HIP/CUDA decoders for all 10 GGUF quant types the pack uses (Q8_0, Q4_K, IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_XS); canonical grids from quant/codecs/iq_grids.h.
#include "../runtime/nemochonk_gguf_iq.hpp"
// GGUF pack loader: Pack::open_gguf + the trunk-encode choice (STRATA_NEMOCHONK_GGUF_TRUNK).
#include "../runtime/nemochonk_gguf_loader.inc"
// The runtime kernel TU that dispatches gate/up and down on the CODE_* enums
// (CODE_IQ3_XXS at nemochonk_kernels.cu:753 and :852) — an engine-family TU, listed for
// provenance, not includeable from a quants header: models/nemochonk/runtime/nemochonk_kernels.cu
// MX trunk variant: see stock_mxfp4.cuh (nemochonk_qsub_trunk.cuh / nemochonk_pp_trunk.cuh).

// ---- env defaults (DOCUMENTATION ONLY; the default stays where it is read) ----
//   STRATA_NEMOCHONK_GGUF_TRUNK = unset (S8_K trunk) | "mx" (MXFP4) | "s4" (S4_K)
//     — read by nemochonk_gguf_loader.inc:306; the -iq3xxs-mx-prior preset sets "mx"
//     (terminal/serve/strata-nemochonk-iq3xxs-mx-prior.json). No engine default exists.

// ---- codec presence (static table; ggml type ids per engine/include/strata/quant/types.hpp) ----
//   IQ3_XXS 18   CODE_IQ3_XXS = 28   decoded (the pack's headline expert type)
//   IQ3_S   21   CODE_IQ3_S   = 30   decoded
//   IQ2_XXS 16   CODE_IQ2_XXS = 26   decoded
//   IQ2_XS  17   CODE_IQ2_XS  = 27   decoded
//   IQ2_S   22   CODE_IQ2_S   = 31   decoded
//   IQ1_S   19   CODE_IQ1_S   = 29   decoded
//   IQ1_M   29   CODE_IQ1_M   = 33   decoded
//   IQ4_XS  23   CODE_IQ4_XS  = 32   decoded
//   Q4_K    12   CODE_Q4_K    = 25   decoded
//   Q8_0     8   CODE_Q8_0    = 24   decoded (dense/trunk side)
//   EXPDEC (the shared q40 expert kernels) is NOT part of this path: this family never includes
//   engine/src/kernels/cuda/iq_kernels.cu.
