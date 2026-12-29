# MTP / DMTP-5 & Speculative Verification Primitive (`strata::primitives::mtp`)

Header-only, zero-STL, zero-heap building blocks shared across Strata's MTP/DMTP-5 drafters, multi-branch speculative tree verifiers, rejection-sampling verifiers, gated-proposal packet rules, and cost-ratio window controllers.

## Consumer Wiring Status (Wave 12B, `P2-05`)

- **Wired in `engine/src/spec/controller.cpp`** (via `#include "../../../primitives/draft/mtp/mtp.hpp"`):
  - `controller.cpp:10-19` (`CostModel::step_ms`) -> `strata::primitives::mtp::clamp_i32` + `analytical_step_ms` (exact for `k <= K_MAX` and `distinct_ratio > 0`; note: for out-of-contract `k > K_MAX`, `analytical_step_ms` clamps `n` at `kMaxCostT = 16` rather than `K_MAX + 1 = 9`).
  - `controller.cpp:30` (`Controller::expected`) -> `strata::primitives::mtp::expected_tokens_chain` (exact for probabilities in `[0, 1]`; clamps non-finite/out-of-range safely).
  - `controller.cpp:35,38` (`Controller::choose`) -> `strata::primitives::mtp::spec_cost_ratio`.
  - `controller.cpp:56` (`Controller::observe`) -> `strata::primitives::mtp::clamp_i32`.
- **Wired in `engine/src/spec/draft_policy.cpp`** (via `#include "../../../primitives/draft/mtp/mtp.hpp"`):
  - `draft_policy.cpp:591,599` (`DraftPolicy::choose`) -> `strata::primitives::mtp::spec_cost_ratio`.
  - `draft_policy.cpp:954` (`p_bucket`) -> `strata::primitives::mtp::clamp_i32`.
  - `draft_policy.cpp:962` (`DraftPolicy::draft_rate`) -> `strata::primitives::mtp::clamp_prob_f64`.
  - `draft_policy.cpp:979,986,997,999` (`DraftPolicy::keep_draft`) -> `strata::primitives::mtp::spec_cost_ratio`.
  - `draft_policy.cpp:1016,1018,1025` (`DraftPolicy::chain`) -> `strata::primitives::mtp::spec_cost_ratio` and `clamp_prob_f64`.
- **Skipped in `engine/src/spec/`** (non-exact semantics or no matching helper):
  - `controller.cpp:35-50` (`choose_best_spec_k` skipped): compares two separate candidate sources (`Lookup` and `Mtp`) with distinct cost curves and rejects via strict `< baseline * (1.0 + min_gain_)` (accepting exact equality), whereas `choose_best_spec_k` scores a single array and accepts via strict `>`.
  - `draft_policy.cpp:591-601` (`choose_best_spec_k` skipped): skips disallowed window sizes via `allowed(k + 1)` mid-loop, compares against `mtp_tokens(p.t) / cost_ms(p.t)` (not `1.0 / cost_ms[0]`), and updates `e` incrementally in O(k) rather than calling `expected_tokens_chain` in O(k^2).
  - `draft_policy.cpp:954` (`mtp_prob_bin8` skipped): `p_bucket` uses 8 uniform bins `(int)(p * 8.0)`, whereas `mtp_prob_bin8` uses non-uniform edges (`0.10/0.15/0.20/0.25/0.32/0.42/0.60`).
  - `draft_policy.cpp:977-1002` (`renewal_reward_continue` skipped): `keep_draft` uses `margin_ / 3.0`, a 1-or-2-step lookahead, and unmeasured-width probing without `spent_ms`.
  - `draft_policy.cpp:1016-1027` (`choose_best_spec_k` skipped): adds `p_mtp * gain` on top of `e0` and filters sizes via `allowed(t_mtp + k)`.
  - `engine/src/spec/suffix_drafter.cpp` (no edits): no trigram/suffix open-addressing lookup helper exists in `mtp.hpp` or `dflash2.hpp`.
- **Deferred until after Phase 3 model moves:** `glimmer`, `nemochonk`, and `inkling2` consumer wiring waits until after their Phase 3 moves (not modified in Wave 12B).

## Shared Math

1. **Exact speculative verification** — greedy chain (`verify_greedy_chain`), greedy parent-indexed tree (`verify_greedy_tree`), and exact distribution-preserving rejection sampling (`spec_verify_row_exact` with `PointOffer` when `q` is absent, never `q = 0`; residual `norm(max(0, p - q))`; `spec_verify_gated_row` for unrenormalized `MuOffer` / `NullTail` / `PlainBonus` with `kProposalErrorToken` on invalid measures or zero residual).
2. **Coupled-draft & head helpers** — Philox counter arithmetic (`coupled_draft_cell`, `coupled_draft_counter`, disjoint tags `1<<61` / `1<<62` / `1<<63`), penalty ring window bounds, `mtp_draft_head_row_cap`, and `mask_proposal_measure_row`.
3. **Speculative cost-ratio & renewal-reward math** — `expected_tokens_chain` (`1 + sum prod p_j`), `spec_cost_ratio`, `choose_best_spec_k`, `renewal_reward_continue` (includes already-spent draft time in both denominators), `analytical_step_ms`, and `proxy_calibrated_top1_prob`.
4. **Closed-loop adaptive MTP controller** — 8-bin empirical acceptance EMA, fast/slow accept rate EMAs, `cur_min_p` smoothing (`[0.14, 0.36]`), and hysteresis `cur_t_cap`.

## Per-Family Audit Matrix (All 5 Model Families)

| Axis | Qwen3.8-Flash-Next (`core/mtp.hpp`, `core/spec_prob.hpp`, `core/gated_proposal.hpp`, `spec/{draft_policy,controller,adaptive_spec_controller,suffix_drafter}.cpp`) | Qwen3.6-35B-A3B (`qwen35/q35_engine.cu`) | Glimmer (`glimmer15/glimmer_kernels.cuh`, `glimmer15/glimmer_engine.cu`) | Nemochonk (`nemochonk/ncx/{ncx_dmtp.inc,ncx_spec2.inc,ncx_mtp_kernels.cuh}`, `pack/metal/nemochonk_dmtp5.metal`) | Inkling2 (`inkling2/cuda/ink_spec.cuh`, `inkling2/cuda/ink_dspark.cuh`) |
| --- | --- | --- | --- | --- | --- |
| Drafter type | Single-layer QSA+MoE MTP + suffix lookup | GGUF-native `nextn` MTP block (`--mtp 0..7`) | DFlash2 only (no MTP layer) | DMTP-5 / Fast Partial-MTP (depth `1..7`) + 2-bit proxy head + Spec2 (`PRED`/`LOOK`/`MTP`) | DSpark block-8 & beam tree (`M = 12..32`) |
| Verify mode | Greedy exact + `STRATA_SPEC_PROB` (`u * q < p`, point-mass fallback, residual `(p-q)+`) + gated `mu`/`NullTail` | Greedy exact (`commit(a + 1)`), optional hybrid rebalance clamp | Greedy exact + `k_verify_leviathan` (`u * q <= p`, residual `(p-q)+`) | Greedy chain (`ncx_dmtp`/`ncx_spec2`) + Metal LiteTree greedy/stochastic (`nemochonk_dmtp5.metal`) | Greedy exact chain & multi-branch tree (`M <= 32`) |
| Cost / window policy | `DraftPolicy` (`CostLearner`, `kShape`, `stale`, `keep_draft`), `Controller`, `AdaptiveSpecController` (8 bins), `STRATA_SPEC_PCUM` | Fixed `--mtp D` (clamped at rebalance boundary) | `DraftPolicy` (`max_window`, `draft_conf`, `adaptive=1`) | `Spec2` renewal-reward gate (spent draft time in both denominators), `dcut` (`0.20..0.35`), 8 prob bins x 2 depths | Fixed block/tree budget (`beam_w`, `max_nodes`, `p2_thr=0.05f`) |
| Draft head cap / proxy | `mtp_draft_head_row_cap` (`max(head_row, q4_row)`) | Full head | Full head | 2-bit proxy (`16384 + 512`) + exact top-64 rescore + `proxy_calibrated_top1_prob` | Screened top-16 / DSpark head |
| Suffix / pred lookup | `SuffixDrafter` (3-gram open-addressing, `WAYS=4`, `min_match >= 3`) + `draft_source.cpp` | None | None | Dual-table stateful cursor `SuffixDrafter` (`LONG_ORDER=8`, `MAX_SLOTS=4`) + `PRED` client cursor | None |
| EOS & budget clamp | Handled in host emit loop | Handled in host emit loop | Handled in host emit loop | `ncx_spec2.inc` truncates `n_acc` before accepted `EOS` and `budget - 1` | Handled in `ink_spec_step_*` |

## Divergences Surfaced During Audit

- **Metal & SYCL LiteTree stochastic rejection bug (Metal fixed Wave 15D; SYCL fixed Wave 16C):** `engine/src/nemochonk/pack/metal/nemochonk_dmtp5.metal` (`dmtp5_philox_litetree_verify`) and `engine/src/nemochonk/pack/sycl/nemochonk_sy_k_spec.cpp` (Stage 4 of `sy_dmtp5_lora_screen_verify_commit`) both now use `dmtp5_sibling_q_sum` (point-mass `1.0f` for non-positive/non-finite `draft_qp`, duplicate-sibling guard) and 2-pass residual `norm(max(0, p - q))` bonus sampling with raw-`p` fallback if `!(isfinite(res_sum) && res_sum > 1e-12f)` (covered by `tools/tests/test_dmtp5_verify.py` and `tools/tests/test_sycl_spec_verify.py`). Note: both store only scalar `draft_qp` per tree node rather than the full `q` distribution, so exact TVD=0 holds for point-mass/2-token/outside-top-K cases and partial scalar `q_t < 1` still cuts TVD vs raw `p`.
- **Point-mass vs zero-q:** `glimmer_kernels.cuh`'s `k_verify_leviathan` uses `q_x > 0 && u * q_x <= p_x` (missing `q` rejects rather than falling back to point mass); `core/spec_prob.hpp` enforces point-mass semantics whenever `Q.n < 0` or `d` is absent from `Q`.
- **Spent-draft-time accounting:** `ncx_spec2.inc` includes already-elapsed `spent_ms` in both denominators of its renewal-reward continuation test (`renewal_reward_continue`), whereas `spec/controller.cpp` only charges `k * draft_ms` per candidate width.
- **No-op `dmtp5` LoRA note:** `ncx_dmtp.inc` omits the 4-slot LoRA / LiteTree adapter tensors (~6.2 MiB saved) in favor of chained autoregressive depth 2..7 directly on `mtp_layers.0`.
