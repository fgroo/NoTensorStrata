# GDN / GDP Primitive (`strata::primitives::gdn_gdp`)

Header-only, zero-STL, zero-heap building blocks shared across Strata's Gated DeltaNet (GDN, `P=1`) and Gated DeltaProduct (GDP, Householder `P=3`) linear-attention kernels.
Wave 11B wired exact semantic matches into `engine/src/kernels/cuda/{gdn,fused_gdn,native_gdn_preprocess}.cu` (verified via offline `gfx1030` `isa-diff`: `0` occupancy losses, `0` new spills).

## Shared Math

Both GDN and GDP execute the same 5-stage gated delta-rule pipeline:

1. **4-tap causal depthwise Conv1D (+ optional SiLU)** — dot over `[history(d_conv-1) | x]` (tap `0` oldest, tap `d_conv-1` newest), optional rounded zero-bias add boundary, optional SiLU, sliding history shift (or tree tap gather).
2. **Per-head L2 norm on `q`/`k`** — `inv = 1 / sqrt(sum(x^2) + eps)` (FP32 or FP64) or `inv = 1 / sqrt(mean(x^2) + eps/N)` with optional separate `1/sqrt(Dk)` scale boundary.
3. **Decay gate & beta write strength** — `g_log = mult * softplus(alpha + dt_bias)` (`softplus(x) = x > 20 ? x : log1p(exp(x))`), optional lower-bound clamp `max(g_log, decay_lower_bound)`, `decay = exp(g_log)`, `beta = sigmoid(beta_raw)`.
4. **Delta-rule recurrence** — decay state by `decay`, run `P` Householder rank-1 updates `delta = (v_p - S k_p) * beta_p; S += delta k_p^T` (`P=1` for GDN, `P=3` for GDP), then readout `o = S q` (with optional `1/sqrt(Dk)` readout scale).
5. **Gated output RMSNorm** — either `(o * inv_rms) * gamma * act(z)` (GDN) or `g = o * act(z); (g * inv_rms) * gamma` (GDP), where `act` is `sigmoid` or `silu`.

## Per-Family Audit Matrix

| Axis | `gdn.cu` | `fused_gdn.cu` | `megakernel_gdn.cu` | `native_gdn.cu` + `native_gdn_preprocess.cu` | `nemochonk_kernels.cu` (was nc_kernels.cu) + `ncx/ncx_gdp_prefill.cuh` + `pack/nemochonk_gdp.cu` |
| --- | --- | --- | --- | --- | --- |
| Order `P` | `1` (GDN) | `1` (GDN) | `1` (GDN, `T=1..8`) | `1` (GDN) | `3` (Householder GDP) |
| State layout | `(S, h_v, S)` (`j` fastest) | `(S, h_v, S)` (`j` fastest) | `(S, h_v, S)` (`j` fastest) | `(S, h_v, S)` (`j` fastest) | `[H, Dv, Dk]` (`dk` fastest) |
| Head pairing | `h % h_k` (modulo) | `h % h_k` (modulo) | `h % h_k` (modulo) | `h % h_k` (modulo) | `1:1` (`h_k == h_v == H`) |
| `HhLayout` | single step | single step | single step | single step | `HhInner` (`[t,h,p,d]`) / `HhOuter` (`[t,p,h,d]`) |
| Conv1D | 4-tap raw (no SiLU) | 4-tap + SiLU + L2 | 4-tap + SiLU + L2 | 4-tap + `__fadd_rn(0)` + raw & SiLU out | 4-tap + SiLU (tiled in-place in `ncx_gdp_prefill.cuh`; tree `taps_row` in `nemochonk_gdp.cu`) |
| L2 norm | FP64 `SumEps`, no `q_scale` | FP32 `SumEps`, no `q_scale` | FP32 `SumEps`, no `q_scale` | FP32 `MeanEpsScaled`, rounded `mul_rn` + `fmaf_rn(1/sqrt(S), 0)` | FP32 `SumEps` (`1e-6f`), `q` scaled by `1/sqrt(Dk)` inside norm |
| `a_param` & decay | Precomputed `gate[h]`, `expf(gate)` | `softplus(a+dt) * ssm_a` (raw `< 0`), unclamped | `softplus(a+dt) * ssm_a` (raw `< 0`), unclamped | `softplus(__fadd_rn(a,dt)) * ssm_a` (raw `< 0`), unclamped | `-exp(A_log)` (`LogNegExp`) or prebaked (`PrebakedNegExp`), `fmaxf(..., decay_lower_bound)` (unclamped in `pack/nemochonk_gdp.cu`) |
| Beta | External `gdn_beta_gate` (`sigmoid`) | Fused `1/(1+__expf(-a))` | Fused `1/(1+__expf(-a))` | `beta_sigmoid` | Fused `sigmoid(beta_raw)` per `(t, h, p)` |
| Decay order | `PreContract` (`s*=g; sk=s.k`) | `FusedPostContract` (`kv=s.k; s=g*s+k*d`) | `FusedPostContract` | `FusedPostContract` | `PreContract` (`s*=g` once, then `P` updates) |
| Readout scale | `None` | `InvSqrtState` (`rsqrtf(S)`) | `InvSqrtState` (`rsqrtf(S)`) | `InvSqrtState` (`1/sqrt(S)`) | `None` (already on `q`) |
| Out norm & gate | FP64 `NormGammaGate`, `Sigmoid` | FP32 `NormGammaGate`, `Sigmoid` (`<false>`) / `SiLU` (`<true>`) | FP32 `NormGammaGate`, `Sigmoid` + fused Q8_1 store | FP32 `NormGammaGate`, `Sigmoid` | FP32 `GateThenNormGamma`, `SiLU` (`g = o * silu(z); g * inv_rms * w`) |
| Chunked prefill | n/a | n/a | n/a (`T <= 8` persistent) | n/a | `ncx_gdp_prefill.cuh` `B=8`/`C=16` Gram-coupled (`gdp_chunk_decay_matrix`); `nemochonk_kernels.cu` (was nc_kernels.cu) WY; `pack/` chunk-64 WY |

## Glimmer Audit Finding

Zero GDN, GDP, or delta-net callers exist in `engine/src/glimmer15/` (verified via repository scan).

## `GdnGdpConfig` Knobs

- `dk`, `dv`, `h_k`, `h_v`, `d_conv`, `householder_p`
- `state_layout`: `S_Hv_S` vs `H_Dv_Dk`
- `hh_layout`: `HhInner` vs `HhOuter`
- `a_param_mode`: `RawNegative` vs `LogNegExp` vs `PrebakedNegExp`
- `has_decay_clamp`, `decay_lower_bound`
- `qk_norm_mode`: `SumEps` vs `MeanEpsScaled`, `norm_accum_f64`, `q_scale_in_l2_norm`, `preserve_rmsnorm_scale_boundary`
- `decay_order`: `PreContract` vs `FusedPostContract`
- `out_scale_mode`: `None` vs `InvSqrtState`
- `out_gate_act`: `Sigmoid` vs `SiLU`
- `out_norm_order`: `NormGammaGate` vs `GateThenNormGamma`, `out_norm_accum_f64`
- `conv_apply_silu`, `conv_zero_bias_rn`, `beta_safe_clamp`

## Consumer Wiring Status (Wave 11B)

| Consumer | Status | Wired Helpers (`file:line`) | Skipped (Reason) |
| --- | --- | --- | --- |
| `engine/src/kernels/cuda/gdn.cu` | Wired | `softplus_f32` (`:36`), `sigmoid_f32` (`:37`), `qk_head_index` (`:60`), `delta_update_scalar` (`:86`), `conv_step_elem` (`:108`), `conv_update_history_row` (`:110`, adds safe `dc <= 1` guard), `l2_norm_inv_f64` (`:128`), `apply_out_gate_act` (`:150`), `compute_beta` (`:222`) | `gdn_step_kernel` staged loop & `state_rank1_update_elem` (preserves shared `ks`/`qs` and non-forced FMA); `gdn_out_norm_kernel` `inv` (uses `ssum / S + eps`, not `MeanEpsScaled`'s `eps / S`) |
| `engine/src/kernels/cuda/fused_gdn.cu` | Wired | `qk_head_index` (`:37`), `delta_update_scalar` (`:52`), `state_rank1_update_elem` (`:57`), `inv_sqrt_pos` (`:67`, `:76`), `conv_step_elem` (`:90`, register-staged `hreg[3]`), `l2_norm_inv_f32` (`:102`) | `gdn_step_norm_kernel` `__expf` gate/act, `gdn_conv_l2_kernel` `__expf` SiLU + in-register `hist` shift, and `gdn_ab_kernel` (all use `__expf`, not `expf`, and `acc + dt[r]`, not `__fadd_rn`) |
| `engine/src/kernels/cuda/native_gdn_preprocess.cu` | Wired | `sigmoid_f32` (`:52`), `conv_step_elem` (`:61`, `zero_bias_rn=true`), `silu_f32` (`:64`), `l2_norm_inv_f32` (`:77`, `MeanEpsScaled`), `f32_mul_rn` (`:81`, `:115`, `:116`), `f32_fma` (`:82`), `compute_beta` (`:88`), `compute_gate_log` (`:100`, `RawNegative`, unclamped), `inv_sqrt_pos` (`:112`), `apply_out_gate_act` (`:118`) | Register-staged `values[1..3]` shift in `conv_silu` (avoids redundant `history` reloads); `warp_sum`/`norm_sum` left untouched |
