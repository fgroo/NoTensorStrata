// models/inkling2mini/quants/unsloth_q2_k_xl.cuh — Tier-2 slot: UD-Q2_K_XL (the served default).
//
// The launcher's default inkling quant ("the parity reference", terminal/bin/notstrata:659-663);
// both presets point at Inkling-2-Mini-UD-Q2_K_XL.gguf (strata-inkling-2-mini.json:18, -upstream:18;
// fork_pack variant adds pack UD-Q2_K_XL-raw at :19). STATE: DEDICATED — the Inkling engine's OWN
// codec path (the shared iq_kernels.cu EXPDEC/FMTS block is NOT this family's path; Q2_K_XL has no
// QuantSpec row in the shared lists). Nothing includes this file: Tier-2 dispatch is designed but
// unwired (dispatch_stats.hpp:141 missing_tier2 hint names this path). Not in any build graph.
// Per-quant detail: models/inkling2mini/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; trust recipe_id from the fingerprinter.
#pragma once

// ---- the files that implement this path (the RDNA2/HIP backend the box serves through) ----
#include "../src/hip/ink_hip_codecs.hip.h"        // .strata v1.1 + GGUF K-quant codecs; Q2_K (t10) at :281
#include "../src/hip/ink_hip_strixhalo_decode.hip.h" // grouped MoE decode: w13_situ :2303 / w2 :2506
// Provenance (backend TU): models/inkling2mini/src/hip/ink_hip_backend.hip.cpp:9744-9746 (launches).
// NVIDIA twin tree (not included by the HIP backend): models/inkling2mini/src/cuda/ (ink_hybrid.cuh,
// ink_moe_cuda.cuh, ink_kernels.cuh).

// ---- env defaults (DOCUMENTATION ONLY; defaults stay in the presets / backend) ----
//   Preset env (strata-inkling-2-mini.json): STRATA_INKLING_PREFILL=1, STRATA_HIP_NVFP4_LEAN=1,
//   STRATA_HIP_NVFP4_TAIL=1, STRATA_GEMM_HIP_PROMPT_F16=1 (also model.json env).
//   NOTENSOR_INKLING_MODEL — substring picker; default = UD-Q2_K_XL (terminal/bin/notstrata:661-670).

// ---- codec presence (static table) ----
//   Q2_K 10 (+ unsloth XL superblocks)  ink's own codec path (ink_hip_codecs.hip.h:281)
//   S_K family (S1.5..S8_K), SF4 (NVFP4), MX8 (MXFP8), Q8_ROW/BF16/F32 trunk — same file (:1-6)
//   Grouped MoE decode: k_halo_moe_grouped_gemv_w13_situ / k_halo_moe_grouped_gemv_w2
//   Q8_G32 trunk shadow (default ON, >= 1 GiB): STRATA_INK_RDNA2_TRUNK_Q8=0 disables
//     (ink_hip_backend.hip.cpp:2253-2257; kernels ink_hip_strixhalo_decode.hip.h:1207,1238,1268,1697,1731)
//   Serves as the parity reference (launcher comment, terminal/bin/notstrata:659-660).
