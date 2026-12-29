# MoE Router & Pool Primitive (`strata::primitives::router_pool`)

Header-only, zero-STL, zero-heap building blocks shared across Strata's MoE routers, residency-biased tail swaps, deterministic route packers, and weighted/shared-expert combine pools.
Wave 11B wired exact semantic matches into `engine/src/kernels/cuda/{native_router,router_top10}.cu` (verified via offline `gfx1030` `isa-diff`: `0` occupancy losses, `1` occupancy win on `route_multi_resident_k`, `0` new spills).

## Shared Math

All MoE routing and pooling consumers follow the same 4-stage pipeline:

1. **Gate scoring** —
   - `Softmax`: `exp(logit - max) / sum_e exp(logit - max)` over all experts (FP32 or FP64; includes the bracketed parallel-FP64 reciprocal test `softmax_inv_bracket_exact_f64`).
   - `Sigmoid`: `1 / (1 + exp(-logit))` with optional finite/`±88` clamp (`safe_sigmoid`).
   - Optional additive bias in `Score` (`p + b`) or `Logit` (`logit + b`) space with NaN-safe bias sanitizing.
2. **Deterministic top-k** — strict `>` with lowest-index tie-break (`better_pair`), optional `NaN -> -FLT_MAX` sanitization, and optional `ResMaskMode` (`MaskBefore` or `ZeroWeightAfter`) plus confidence-gated residency tail swap (`apply_resident_tail_swap`).
3. **Renormalization** — fixed rank-order sum with:
   - `ClampMin`: `routed_scale / max(sum, 2^-14)`
   - `ZeroIfNonPos`: `sum > 0 ? routed_scale / sum : 0`
   - `AddEps`: `routed_scale / (sum + 1e-20f)`
4. **Combine & route pool** — fixed rank-order `r = 0..k-1` weighted reduction (optional `0.0f + p` hit rounding, per-expert tail scale, unscaled or `sigmoid`-gated shared expert addition), plus deterministic `pack_expert_routes_deterministic` (`OOB id -> 0`), `situ_act`, `clamped_relu2`, and `half_sum_guard_shift`.

## Per-Family Audit Matrix

| Axis | `router_top10.cu` | `native_router.cu` | `native_moe.cu` | `inkling2_moe.cu` + `inkling2/moe.cpp` | `nemochonk_kernels.cu`, was nc_kernels.cu (`k_moe_router_topk_*`) | `ncx/ncx_mtp_kernels.cuh` + `pack/nemochonk_moe_tc.cu` + `pack/nemochonk_tier1_accel.cu` |
| --- | --- | --- | --- | --- | --- | --- |
| Shapes | `E <= 512` (wave64/S6 fast), `k <= 64` | `512/10` (Flash-Next), `256/8` (Qwen3.6) | `k = 1..15` (`KU = 10` vec4/hits fast path) | `E = 128`, `n_ff = 1152`, `M=4` tiles | `E <= 512`, `K <= 16` | `E = 512`, `K <= 10` (MTP & pack) |
| Gate | `Softmax` (FP64 `exp` + serial `double` sum; bracketed fast reciprocal in S6) | `Softmax` (FP32 `expf` + warp sum) | Combine only | Combine + `situ` + `half_sum_guard_shift` | `Sigmoid` (`nc_safe_sigmoid`, `±88` clamp) | `Sigmoid` (`pack` raw; `ncx` raw) |
| Bias | `None` | `None` | n/a | n/a | `Score` (`sc + b`) or `Logit` (`lg + b`), NaN bias -> `0` | `Score` (`p + b`) |
| NaN policy | `PropagateSkip` (NaN fails `>`) | `ReplaceNegFltMax` (`-FLT_MAX`) | n/a | n/a | `ReplaceNegFltMax` (`-FLT_MAX` / `+FLT_MAX`) | n/a (`pack` assumes finite) |
| Tie-break | Lower index wins | Lower index wins | n/a | Route-order stable pack (`OOB -> 0`) | `better_pair` (lower index wins) | Lower index wins |
| Renorm | `ClampMin` `2^-14` (FP64) | `ClampMin` `2^-14` (FP32; swapped tail uses un-clamped softmax of top-10) | n/a | n/a | `ZeroIfNonPos` (`sum > 0 ? scale/sum : 0`) | `AddEps` (`routed_scale / (sum + 1e-20f)`) |
| Residency / mask | None | `apply_resident_tail_swap` (`lo..hi`, `tau_w=0.080`, `tau_mass=0.140`, `kept_cold_bits`) | Hit mask override (`combine_k10_vec4_hits`) | n/a | None | `ncx`: `MaskBefore` (`mode=0`) / `ZeroWeightAfter` (`mode=1`); `pack`: per-row `active_mask` |
| Combine & shared | n/a | n/a | Fixed `0..k-1`, `ZADD` (`0+p`), `Unscaled` or `SigmoidGated` shared (`__fmul_rn`) | `w[r] * s_down[e]` fixed router order; deterministic `pack_expert_routes_deterministic` | Combine in expert kernels (`d_clamped_relu2` BF16-rounded) | `pack/tier1_accel`: fixed `0..top_k-1` latent sum + `clamped_relu2` + `ur + u_shared` |

## Glimmer Audit Finding

Zero MoE router, MoE combine, or shared-expert kernels exist in `engine/src/glimmer15/`.
The only `top_k` / `topk` hits in `engine/src/glimmer15/` are DFlash drafter vocab-logit candidate selection (`k_topk16`, `selector_topk = 16`) and speculative token sampling (`top_k`/`top_p`/`min_p`).

## Config Knobs

- `RouterConfig`: `n_expert`, `top_k`, `routed_scale`, `clamp_min`, `renorm_eps`, `accum_f64`, `sanitize_bias_nan`, `safe_sigmoid`, `gate_mode`, `bias_space`, `nan_policy`, `renorm_mode`, `res_mask_mode`
- `ResidentSwapConfig`: `rank_lo`, `rank_hi`, `logit_margin`, `tau_rank_weight`, `tau_cum_mass`
- `CombineConfig`: `top_k`, `zero_add_hits`, `use_expert_tail_scale`, `shared_gate_mode`

## Consumer Wiring Status (Wave 11B)

| Consumer | Status | Wired Helpers (`file:line`) | Skipped (Reason) |
| --- | --- | --- | --- |
| `engine/src/kernels/cuda/native_router.cu` | Wired | `kDefaultMinWeightSum`/`RenormMode::ClampMin` (`:35-40`), `ResidentSwapConfig` (`:42`, `:359-360`, `:526-527`), `better_pair` via `better_valid_pair` with `__builtin_assume` (`:43-49`, `:124`, `:177`, `:233`, `:492`), `f32_isnan_bits`/`kNegFltMax` (`:110`, `:163`, `:219`, `:478`), `compute_renorm_scale_f32` (`:135`, `:186`, `:242`, `:502`), `bitset_test` (`:369`, `:535`) | `sanitize_router_key` (clamps `±inf` to `±FLT_MAX`; kernels only replace NaN -> `-FLT_MAX`); `better_pair` in `route_resident_k`/`route_multi_resident_k` swap scan (on NaN `ov` with `bi == -1`, `better_pair` returns `true` vs original `false`); `atomicOr` on `s_kept_cold` (non-atomic `bitset_set` unsafe) |
| `engine/src/kernels/cuda/router_top10.cu` | Wired | `kDefaultMinWeightSum`/`RenormMode::ClampMin` (`:66-71`), `better_pair` via `better_valid_pair` with `__builtin_assume` (`:73-79`, `:172`, `:183`, `:370`), `compute_renorm_denom_f64` (`:199`, `:380`, `:391`), `softmax_inv_bracket_exact_f64` (`:338`) | `router_top10_wave_kernel` under `STRATA_HIP_GFX906` (not part of `gfx1030` offline `isa-diff` gate; verified compile-only on `gfx906`) |
