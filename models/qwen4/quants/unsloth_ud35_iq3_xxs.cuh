// models/qwen4/quants/unsloth_ud35_iq3_xxs.cuh — Tier-2 slot: Unsloth UD3.5-IQ3_XXS.
//
// Inspected from Qwen4-35B-A3B-UD3.5-IQ3_XXS-00001-of-00002.gguf (split 0 of 2; 911 tensors,
// quantized_by=Unsloth, imatrix_unsloth.gguf, 93 chunks).
// Fingerprint (tools/quant_recipe_fingerprint.py):
//   recipe_id:        "unsloth"
//   fingerprint_hash: 9ee7ff986ed7a71952a69a693180a8d48f4d9f9a8d637d5557099f2a21d9d444
//   expert_quant_histogram: {IQ3_S: 80, IQ3_XXS: 16, IQ4_XS: 16, Q4_K: 11}
//   quant_histogram:        {Q8_0: 362, F32: 335, IQ3_S: 80, Q5_K: 31, Q4_K: 25,
//                            BF16: 24, Q6_K: 21, IQ3_XXS: 16, IQ4_XS: 16, F16: 1}
//
// STATE: inspected + RDNA2 Q4_K down16 row-streaming optimization landed in shared iq_kernels.cu
//        (offline-compiled gfx1030 + gfx1100, 0 new warnings, 0 spills). Pending PLE shard 2,
//        packing (iq_pack.py --compat-bf16), standalone parity, and end-to-end RX 6800 gate.
//        Nothing includes this header yet: Tier-2 dispatch is unwired (dispatch_stats.hpp:141).
//
// TIER-2 SLOT — keep Tier 1 (quant/kernels/arch/<arch>/) and Tier 0 fallbacks intact; trust
// recipe_id + fingerprint_hash from tools/quant_recipe_fingerprint.py, never the filename.
#pragma once

// ---- the files that implement this path ----
#include "../../../engine/src/kernels/cuda/iq_kernels_internal.hpp"
//   Expert types used (all present in STRATA_GU_FMTS / STRATA_D_FMTS / STRATA_MMVQ_FMTS):
//     IQ3_S   (21) — 80 tensors (32/40 trunk gate/up, 16/40 trunk down)
//     IQ3_XXS (18) — 16 tensors (8/40 trunk gate/up)
//     IQ4_XS  (23) — 16 tensors (16/40 trunk down)
//     Q4_K    (12) — 11 tensors (8/40 trunk down blk 16..23 + blk 40 NextN gate/up/down)
//   Zero IQ1_* or IQ2_* expert tensors.
//
// ---- exact 41-layer role/format map (blk 0..40) ----
//   blk  0.. 7 : GU=IQ3_XXS, D=IQ3_S   | GDN qkvg=Q5_K, out=Q8_0 | QSA q/o=Q6_K, k/v=Q8_0
//   blk  8..15 : GU=IQ3_S,   D=IQ4_XS  | GDN qkvg=Q5_K, out=Q8_0 | QSA q/o=Q6_K, k/v=Q8_0
//   blk 16..23 : GU=IQ3_S,   D=Q4_K    | GDN qkvg=Q5_K, out=Q8_0 | QSA q/o=Q6_K, k/v=Q8_0
//   blk 24..31 : GU=IQ3_S,   D=IQ4_XS  | GDN qkvg=Q5_K, out=Q8_0 | QSA q/o=Q6_K, k/v=Q8_0
//   blk 32..39 : GU=IQ3_S,   D=IQ3_S   | GDN qkvg=Q5_K, out=Q8_0 | QSA q/o=Q6_K, k/v=Q8_0
//   blk 40     : GU=Q4_K,    D=Q4_K    | NextN QSA q/k/v/o=Q4_K, shexp=Q4_K, hc_*=Q4_K,
//                nextn.{eh_proj,hc_head_down,hc_head_up}=Q4_K, indexer.{k,q}_proj=BF16
//
// ---- dense layout & 16 GiB VRAM footprint vs GSQ-RCO-IQ3_XXS ----
//   dense:     2,361.8 MiB (vs 2,827.6 MiB GSQ-RCO -> -465.8 MiB, -16.5% freed for expert cache/KV)
//   exps_gu:   8,896.0 MiB (vs 7,676.0 MiB GSQ-RCO -> +1,220.0 MiB)
//   exps_down: 5,232.0 MiB (vs 4,304.0 MiB GSQ-RCO ->   +928.0 MiB)
//   total:    16,489.8 MiB (vs 14,807.6 MiB GSQ-RCO -> +1,682.2 MiB)
//   Dense role formats:
//     Q8_0: attn_k/v (10), ssm_out (30), ssm_beta_alpha (30), output_hc_down/up (1), shexp (40), hc_* (40)
//     Q6_K: attn_q (10), attn_output (10), output (1)
//     Q5_K: attn_qkv_gate (30), token_embd (1; embed_type_supported(13) == true via is_iq(13))
//     F16:  ple_conv1d (1; matches iq_pack.py FORM native F16)
//     BF16: indexer.k_proj/q_proj (11), ple_key/ple_value (1)
//   Packing note: iq_pack.py --compat-bf16 converts the small Q8_0 hc_*/output_hc_*/ssm_beta_alpha
//   and blk.40 Q4_K hc_*/nextn.* projections to BF16, and qwen4_fused_splits() splits attn_qkv_gate
//   into BF16 rows in dense.bin (while native_dense.cpp:272 serves Q5_K natively from GGUF mmap).
//   attn_k/v, ssm_out (Q8_0), attn_q/o (Q6_K), token_embd (Q5_K), and ple_conv1d (F16) stay native.
//   Standing engram rule: BF16 engram (Qwen4-35B-A3B-ngram-BF16.gguf / engram-BF16) for ALL Qwen4
//   quants regardless of lab (Q8_0 engram is for ALL Qwen3.8-Flash-Next quants).
//
// ---- gfx1030 (RX 6800) EXPDEC kernel profile & UD3.5-specific optimization ----
//   Baseline (docs/dev-log/isa-baseline/qwen4_lite_hot.gfx1030.json, n_embd=2048 -> XB=64, n_ff=512):
//     IQ3_S   (21) GU: expdec_gu_kernel<21, 2, 4, 64>  124 VGPR, 12800 B LDS, 0 spill (8 waves/SIMD VGPR, 5 LDS-capped)
//     IQ3_XXS (18) GU: expdec_gu_kernel<18, 2, 4, 64>  110 VGPR, 10752 B LDS, 0 spill (9 waves/SIMD VGPR, 6 LDS-capped)
//     IQ3_S   (21) D : expdec_down16_kernel<21, 4>      48 VGPR,  6272 B LDS, 0 spill (16 waves/SIMD VGPR, 10 LDS-capped; standalone pre-patch: 47)
//     IQ4_XS  (23) D : expdec_down16_kernel<23, 4>      45 VGPR,  2176 B LDS, 0 spill (16 waves/SIMD; standalone pre-patch: 46)
//     Q4_K    (12) D : expdec_down16_kernel<12, {1,2,4}> (20% of trunk downs, blk 16..23):
//       JSON baseline: R=1/2/4 = 81/109/173 VGPR, 66 SGPR, 2176 B LDS, 0 spill (10/9/5 waves/SIMD)
//       BEFORE (standalone pre-patch, ed_down16_rows hoists w[R][2] + s[R][NC]):
//         R=1:  82 VGPR / 65 SGPR / 2176 B LDS / 0 spill / 10 waves/SIMD
//         R=2: 112 VGPR / 65 SGPR / 2176 B LDS / 0 spill /  9 waves/SIMD
//         R=4: 167 VGPR / 65 SGPR / 2176 B LDS / 0 spill /  5 waves/SIMD  (q40 default DR=4 -> 2 WG/WGP)
//       AFTER (RDNA2 gfx1030..1032 row-streaming TD==12 path in engine/src/kernels/cuda/iq_kernels.cu):
//         R=1:  76 VGPR / 59 SGPR / 2176 B LDS / 0 spill / 12 waves/SIMD
//         R=2:  77 VGPR / 63 SGPR / 2176 B LDS / 0 spill / 12 waves/SIMD
//         R=4:  77 VGPR / 63 SGPR / 2176 B LDS / 0 spill / 12 waves/SIMD  (6 WG/WGP; 2.4x waves/SIMD)
//   Arithmetic order matches ed_down16_rows<12> verbatim (hb=0 then hb=1, __fadd_rn, s26ts::tplain<8>).
//   Non-RDNA2 targets (e.g. gfx1100 verified offline: 79/106/159 VGPR) stay unchanged.
//
// ---- env contract (DOCUMENTATION ONLY; serving contract lives in terminal/bin/notstrata) ----
//   Inherits standard q40 RDNA2 block:
//     STRATA_EXPDEC=1  STRATA_EXPDEC_R=2  STRATA_EXPDEC_MINB=2  STRATA_EXPDEC_DOWN=1
//     STRATA_EXPDEC_DR=4  STRATA_EXPDEC_DRB=0  STRATA_EXPDEC_GSW_KQ=1  (fuses blk 40 Q4_K GU)
//     STRATA_W32_FDOT2=1  STRATA_RDNA_KQ_GFX1030=1  STRATA_VERIFY_DEVICE_HITS=1
//   STRATA_EXPDEC=0 disables the EXPDEC kernels.
//   Follow-up (GPU-gated, not applied here): evaluate expdec_gu_kernel<12,2,4,64> (107 VGPR, 0 spill)
//   vs <12,2,2,64> (151 VGPR) on blk 40 NextN and CU-mode safety once Wave 4 audits EXPDEC.
