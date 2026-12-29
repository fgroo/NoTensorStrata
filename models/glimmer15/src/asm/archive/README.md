# Archived Glimmer 1.5 `fq4_sdot8_q4_256` Assembly Microkernels

These three Wave 3 `v_dot8_i32_i4` (`W4A4`) microkernels are kept for reference only (not embedded in any HSACO and not used at runtime):

- `fq4_sdot8_q4_256_128x64_gfx1030.s`
- `fq4_sdot8_q4_256_128x128_gfx1030.s`
- `fq4_sdot8_q4_256_128x64_128t_gfx1030.s`

## Why Wave 3 Reverted Them

Per `docs/dev-log/WAVE3-SDOT8-AND-DFLASH2-V2-20261221.md`:

- **Unsplit `k=0`:** reached `79.2 TFLOPS E2E` (`1.50x` prefill) but suffered quality collapse, looping `220 200` from token 29 on Glimmer 1.5.
- **Outlier-split `k=8`:** reduced `1%_15x_out` error `7.2x` (`0.373 -> 0.052`) and recovered prefix `0..42` + tail `53..63`, but naive scatter-gather residual dropped throughput to `3.4 TFLOPS E2E` (`21.33s` vs `1.64s`).
- `STRATA_RDNA2_SDOT8_FQ4` remains blocked; `glimmer_fq4_sdot8_hsaco.hpp` and `glimmer_fq4_sdot8_q4_256.cuh` were deleted in Wave 3.

Any revisit needs a coalesced K-major sparse residual matmul before re-gating behind an opt-in env flag.
