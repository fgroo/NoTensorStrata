// models/inkling2mini/quants/unsloth_iq1_s.cuh — Tier-2 slot: UD-IQ1_S.
//
// Served through the launcher's substring picker (NOTENSOR_INKLING_MODEL=IQ1_S; default alternative
// to UD-Q2_K_XL, terminal/bin/notstrata:661-670). STATE: DEDICATED — the family's own per-quant
// kernels, not the shared iq_kernels.cu block. Nothing includes this file: Tier-2 dispatch is
// designed but unwired (dispatch_stats.hpp:141 missing_tier2 hint names this path). Not in any
// build graph. Per-quant detail: models/inkling2mini/quants/STATUS.md.
//
// TIER-2 SLOT — keep Tier 1/0 fallbacks intact; trust recipe_id from the fingerprinter.
#pragma once

// ---- the files that implement this path ----
// IQ1_S (ggml 19) block decode — 50 B/256, canonical grids, checked to difference 0 by
// ink_gguf_quant_cross_test.cpp (header comment :3-7):
#include "../src/hip/ink_hip_iq_codecs.hip.h"     // IQ1_S decode at :102; IQ3_S at :58; types 16/17/22/42 at :3
#include "../src/hip/ink_hip_strixhalo_decode.hip.h" // grouped w13_situ :2303 / w2 :2506; Q8_G32 trunk :1207..
// NVIDIA twin tree (per-quant family; the HIP backend does not include it):
//   models/inkling2mini/src/cuda/ink_moe_cuda.cuh — k_ink_moe_gu_gguf_dp4a :1164,
//   k_ink_moe_dn_gguf_dp4a :1221, k_ink_moe_iq_tc :1502, k_ink_moe_q80_tc :1286,
//   GSQ type-skip word ink_rco_tc_skips :1156 (bits for 16/17/18/19/21/22/42)
//   models/inkling2mini/src/cuda/ink_hybrid.cuh — hybrid engine (doorbell + CPU expert pool + ring)

// ---- env defaults (DOCUMENTATION ONLY; defaults stay where they are read) ----
//   STRATA_INK_RDNA2_TRUNK_Q8=0 (alias STRATA_INKLING2MINI_RDNA2_TRUNK_Q8) disables the Q8_G32
//   trunk shadow (default ON with >= 1 GiB headroom; ink_hip_backend.hip.cpp:2253-2257).

// ---- codec presence (static table) ----
//   IQ1_S 19 dedicated decode (ink_hip_iq_codecs.hip.h:102) + grouped dp4a/TC MoE kernels
//   Measured: MoE decode 1.57-1.63x vs monolithic (w13 7.01->4.47 ms, w2 3.90->2.40 ms);
//   q8=0 plain decode 46.5; PP 589.6 @2K (3.30x) — docs/guides/OPTIMIZED-QUANTS.md inkling rows.
//   3x bit-exact h1499 determinism + 4/4 160/160 real-text greedy parity (q8=0/1 x DFlash2).
