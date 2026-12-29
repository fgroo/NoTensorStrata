# DFlash2 Drafter Primitive (`strata::primitives::dflash2`)

Header-only, zero-STL, zero-heap building blocks shared across Strata's DFlash2 / block-diffusion drafters, candidate selectors, confidence-window rules, and adaptive pause/load governors.

## Consumer Wiring Status (Wave 12B, `P2-05`)

- **Wired in `engine/src/kernels/cuda/dflash2.cu`** (via `#include "../../../../primitives/draft/dflash2/dflash2.hpp"`; offline `gfx1030` `isa-diff`: 214 kernels, 4 changed, `occ_losses=0`, `new_spills=0`, `regression=False`):
  - `dflash2.cu:39` (`bf16f`) -> `strata::primitives::dflash2::bf16_to_f32` (0 ISA diff in `select_kernel<false>`).
  - `dflash2.cu:1866` (`better`) -> `strata::primitives::dflash2::better_cand` (used by `topk_part_w32_kernel`, `topk_merge_w32_kernel`, `topk_part_kernel`, `topk_merge_kernel`; `topk_part_w32_kernel<2,8,16>` 0 diff, `<4>` SGPR `22->18`, `topk_part_kernel` VGPR `22->13` / `cndmask` `17->16` / `lgkmcnt_precise` `2->0`, `topk_merge_kernel` VGPR `23->16` / `cndmask` `14->3`, `topk_merge_w32_kernel` VGPR `23->23` / `cndmask` `5->8` / `sgprs` `21->26` / `vmcnt_precise` `4->7`).
  - `dflash2.cu:2062,2073,2113` (`select_kernel`) -> `strata::primitives::dflash2::token_id_valid` (0 ISA diff).
  - `dflash2.cu:2095` (`select_kernel`) -> `strata::primitives::dflash2::sanitize_score(..., kNegInf)` (0 ISA diff).
- **Skipped in `engine/src/kernels/cuda/dflash2.cu`** (non-exact semantics or codegen):
  - `dflash2.cu:65,72` (`df2_topk_step`, `df2_topk_step3` across `v_permlanex16_b32` / DPP `row_xmask`): kept inline — `better_cand`'s bitcast `f32_isnan_bits` cannot be folded across opaque shuffle intrinsics even with `__builtin_assume` (verified: `+16..+27` `cndmask_count` and `+2..+4` VGPRs in `topk_part_w32_kernel` / `topk_merge_w32_kernel`; side-effect-free `__builtin_assume(!__builtin_isnan(...))` and bitcast `__builtin_assume` did not eliminate the extra checks).
  - `dflash2.cu:1957,2036` (`topk_merge_w32_kernel`, `topk_merge_kernel` `idx_map` remap): skipped `remap_vocab_id` — empty-slot fallback is `0` (not `-1`) and raw `idx_map ? idx_map[ix] : ix` preserves negative entries without silently mapping them to token `0`.
  - `dflash2.cu:2103,2111` (`select_kernel` argmax/softmax): skipped `selector_pick_and_normalize` — uses `__expf` (fast exp) and `1.0f / z` instead of IEEE `expf(cs - m_ref) / denom`, and breaks exact bilinear score ties by candidate slot index `j` (`sc[j] > bv`) rather than lowest token id `tok[i * kDf2TopK + j]`.
  - `dflash2.cu:1087-1097` (`attn_merge_kernel`): skipped `merge_lse_pair` — uses `__expf` and fuses output vector `o = fmaf(p[2 + d], w, o)` into the merge loop.
- **Not wired in `engine/src/spec/`** — `window_rule.hpp` (under `engine/include/strata/spec/`, outside Wave 12B scope) holds the window rules; `draft_policy.cpp`, `controller.cpp`, and `suffix_drafter.cpp` have no exact `dflash2::` helper matches (`draft_policy.cpp:954` uses 8 uniform bins, not `pcum_bin`'s 10 decile bins).
- **Deferred until after Phase 3 model moves:** `glimmer`, `nemochonk`, and `inkling2` consumer wiring waits until after their Phase 3 moves (not modified in Wave 12B).

## Shared Math

1. **Deterministic top-K & vocab remapping** — strict `>` with lowest-token-id tie-break (`better_cand`), NaN/non-finite exclusion, insertion into caller-owned descending buffer (`topk_row_f32`), and bounds-checked subset-to-full remapping (`remap_vocab_id`).
2. **Bilinear candidate selector** — `score = unary + sum_k pred[prev, k] * gate[k] * succ[cand, k]` with out-of-range id guards, optional `tanh` softcapping (`softcap_f32`), numerically safe LSE merge (`merge_lse_pair`), full-vocab tail extraction (`compute_tail_lse`), and 3 normalization policies (`TopKOnly`, `TopKOnlyZeroFloor`, `TopKPlusTail`).
3. **Verify-window & confidence rules** — `choose_verify_window` (per-slot `spec_min_p`, chain-product `draft_conf`, `kept_rows` clamp), `skip_draft_for_lookup`, and 10-bin online cumulative-survival calibrator (`pcum_init` / `pcum_admit_step` / `pcum_update`).
4. **Adaptive long-context pause/probe** — EMA(`accepted`) pause/resume state machine (`adaptive_pause_*`) using `sliding_window` position prior, warmup rounds, solo probe interval, and resume bonus.
5. **Hardware caps & residency budget** — `dflash2_auto_cap`, `dflash2_small_nvidia`, `eval_draft_load_budget`, and `is_plain_step_by_ctx`.

## Per-Family Audit Matrix (All 5 Model Families)

| Axis | Qwen3.8-Flash-Next (`core/dflash2.hpp`, `kernels/cuda/dflash2.cu`, `spec/window_rule.hpp`, `core/draft_cap.hpp`, `program/generate.cpp`) | Qwen3.6-35B-A3B (`qwen35/q35_engine.cu`) | Glimmer (`glimmer15/glimmer_draft_policy.hpp`, `glimmer15/glimmer_kernels.cuh`, `glimmer15/glimmer_engine.cu`) | Nemochonk (`nemochonk/ncx/*`, `pack/*`) | Inkling2 (`inkling2/cuda/ink_dflash2_kernels.cuh`, `inkling2/dflash2_kernels.cu`, `core/ink_draft_rule.hpp`) |
| --- | --- | --- | --- | --- | --- |
| DFlash2 present? | Yes (`block=8`, `L=5`, `ring=2064`) | No (MTP-only) | Yes (`block=16`, `L=5`, `ring=2048`) | No (DMTP-5 / Spec2) | Yes (`block=8`, `L=5`, `ring=2112`) |
| Top-K & tie-break | `k=16`, strict `>`, lower id wins (`topk_part/merge[_w32]_kernel`) | n/a | `k=16`, `-1e30f` sentinel, strict `>`, lower id wins (`k_topk16`) | n/a | `k=16`, `INT32_MAX` sentinel, strict `>`, lower id wins (`k_df2_tile_part/merge`) |
| Vocab remap | Optional `idx_map` in merge kernel (`p >= 0 ? idx_map[ix] : 0`) | n/a | Full vocab (no `idx_map`) | n/a | Full vocab / tiled screen GEMM (`k_df2_screen_gemm`) |
| Selector norm | `TopKOnly` (`1 / z` over finite top-16; returns `(-1, 0)` on empty/non-finite) | n/a | `TopKOnlyZeroFloor` (`exp(s - smax) / max(z, 1e-12f)`), emits all 16 `cand_q` | n/a | `TopKPlusTail` (softcapped `cap * tanhf(v / cap)` + full-vocab tail `(m_all, l_tail)`) |
| Window / conf rule | `spec/window_rule.hpp` (`spec_min_p`, `draft_conf`, `kept_rows`, `skip_draft_for_lookup`) + `STRATA_SPEC_PCUM` (10 bins, `s1=0.40`, `s2=0.57`, `alpha=1/64`) | n/a | Calls `strata::spec::choose_window` verbatim on `df_cand_q` | n/a | `core/ink_draft_rule.hpp` residency veto (`0.10`, `below_sm80 && !sm60`) & ctx cutoff (`2048`/`3072`) |
| Adaptive pause | Uses `spec/draft_policy.cpp` cost learner (see `mtp/README.md`) | n/a | `adaptive=1`, `min_acc=3.0`, `ema_alpha=0.1`, `warmup=12`, `probe=32`, `resume=+2.0`, `win=2048` | n/a | Plain-step context rule (`hybrid >= 2048`, `sm<80 >= 3072`) |
| Accept compare | Core `spec_prob.hpp`: strict `<` (`u * q < p`), missing `q` = point mass | n/a | `k_verify_leviathan`: `<=` (`u * q <= p`), `q == 0` rejects | n/a | Greedy exact match (target argmax) |

## Divergences Surfaced During Audit

- **Normalization mismatch:** Flash-Next (`TopKOnly`) and Glimmer (`TopKOnlyZeroFloor`) normalize winner confidence over top-16 only, whereas Inkling2 (`TopKPlusTail`) folds the full-vocab residual tail `(m_all, l_tail)` into the denominator.
- **Accept boundary mismatch:** Glimmer's `k_verify_leviathan` checks `q_x > 0 && u * q_x <= p_x` (treats missing `q` as rejection instead of point mass), whereas `core/spec_prob.hpp` uses strict `<` and treats missing `q` as a delta point mass.
- **Non-finite guards:** `select_kernel` guards `prev` and `tok` bounds plus `isfinite(s)` / `isfinite(z) && z > 0`; `k_dflash_selector_chain15` lacked an explicit `isfinite` check on `s_scores` and `smax`, which `selector_pick_and_normalize` enforces unconditionally.
- **Vocab-subset fallback:** `topk_merge_w32_kernel` mapped empty slots to token `0`; `remap_vocab_id` returns `fallback_id` (default `-1` in `topk_row_f32`) so invalid slots never masquerade as token `0`.
