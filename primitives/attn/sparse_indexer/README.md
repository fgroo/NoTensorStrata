# Sparse-Attention Indexer Primitive (`strata::primitives::sparse_indexer`)

Header-only, zero-STL, zero-heap building blocks shared across Strata's sparse-attention indexers.

## Wiring Status

- **Wave 10D (QSA consumers wired, `gfx1030` offline `isa-diff` verified `0L/0S`, unstaged):**
  - `engine/src/kernels/cuda/native_qsa_indexer.cu` — relative `#include "../../../../primitives/attn/sparse_indexer/sparse_indexer.hpp"`; wired `pool_mean_elem`, `rmsnorm_scale`, `rmsnorm_elem` in `append_body`, `append_first`, and `append_blocks`, plus `pool_index` and `block_token_start` in `append_body`. (`rope_scaled_angle` / `rope_tab_cs` / `mrope_pos` kept local since `rope_rotate_pair` calls raw `sincosf`.)
  - `engine/src/kernels/cuda/native_qsa_score.cu` — relative include; wired `f32_fma`, `relu`, `f32_add_rn`, and `IndexerConfig{}.tail_bias` (`1e9f`) in the HIP `scalar_score_kernel` path (`#else` branch). CUDA-only `score_kernel` (`#if !defined(__HIPCC__)`) left untouched pending `nvcc` verification.
  - `engine/src/kernels/cuda/qsa_select.cu` — relative include; wired `score_to_order_key(s, true)` behind `order_key(float)` (covering all 18 call sites), `block_token_weight` (7 sites), `relu` (2 sites: `block_scores_kernel`, `block_scores_tail_kernel`), and `IndexerConfig{}.tail_bias` (5 sites). CUDA-only `tp_key_float` (`#if !defined(__HIPCC__)`) and extra `d > 0.0f ? d : 0.0f` sites (lines 284, 443, 579, 692, 1025, 1711, 3694, 3788) left untouched for minimal scope.
- **Read-only follow-up candidates (not edited in Wave 10D):**
  - `engine/src/hy4flash/run/hy4_indexer.hip.h`:
    - `rope_pair_i` (lines 11-18; called at 74, 89, 298, 314) -> `rope_inv_freq` + `rope_rotate_pair`
    - `k_idx_pool` / `k_idx_pool_tree` (lines 66-67, 290-291) -> `rmsnorm_scale` / `rmsnorm_elem` (and `pool_softmax_gated_elem` if layout matches without extra FP16 loads)
    - `f2key` (line 137; called at 172, 193, 213, 234, 392, 412, 430, 451) -> `score_to_order_key(f, false)`
    - `k_idx_score` (line 131 `fmaxf(dsum, 0.0f) * shw[h]`) -> `relu` (FP16 `h2_dot_f32` dot loop kept local)
    - `k_idx_select` (lines 162-246, 382-463) -> `order_key_digit` / `order_key_prefix_match` (if zero regression on `gfx1030`)
  - `engine/src/nemochonk/pack/nemochonk_dsa_mqa.cu`:
    - `dsa_indexer_block_ub_kernel` (lines 37-69) -> `envelope_block_upper_bound_f32` (uses FP8 min/max envelope layout)
    - Host block-sort / pruning loop (lines 463-470) -> `should_prune_block_ub` (slack `1e-4f`)
    - Dual-half `split_d` accumulation (lines 386, 430, 484-492, 580, 604) -> `dot_f32(..., split_d)` / `relu_weighted_score_f32` (with FP8 decode adapter)
  - `engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh`:
    - `ord_u32` (lines 15-18; called at 99-109, 130) -> `score_to_order_key(f, false)` (identical bit-flip bijection; note 11+11+10-bit radix histogram layout differs from 8-bit `order_key_digit`)
- **Wave 11D (Hy4Flash + Nemochonk consumers wired, `gfx1030` offline `isa-diff` verified `0L/0S`, unstaged):**
  - `engine/src/hy4flash/run/hy4_indexer.hip.h` — relative `#include "../../../../primitives/attn/sparse_indexer/sparse_indexer.hpp"`; wired `rope_inv_freq` + `rope_rotate_pair` in `rope_pair_i` (covering all 4 call sites), `rmsnorm_scale` + `rmsnorm_elem` in `k_idx_pool` and `k_idx_pool_tree`, `relu` in `k_idx_score` and `k_idx_score_tree`, `score_to_order_key(f, false)` in `f2key` (covering all 8 call sites), and `order_key_prefix_match` + `order_key_digit` in `k_idx_select` and `k_idx_select_tree`. Kept `pool_softmax_gated_elem` out (uses `__half` inputs and `__expf`, not `float*` and `expf`). On `gfx1030`, 8/10 kernels are metric-identical; `k_idx_score` and `k_idx_score_tree` show `Sel 0->1` / `3->4` (`+4B` each, `v_max_f32_e32` -> `v_cmp_lt_f32_e32` + `v_cndmask_b32_e32`), `0L/0S`.
  - `engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh` — relative include; wired `score_to_order_key(f, false)` in `ord_u32` (all 10 sites in `k_topk_det_fast`) and `f32_fma` + `relu` in HIP `k_dsa_indexer_scores_fdot2_hip` (8 sites). Left 11+11+10-bit radix shifts and CUDA-only `k_dsa_indexer_scores_fast` (`#if !defined(STRATA_USE_HIP)`, no `nvcc`) untouched. On `gfx1030` (via real `ncx_kernels.cu`, 633 kernels), 632/633 kernels are unchanged (including `k_topk_det_fast`); `k_dsa_indexer_scores_fdot2_hip` shows `Sel 0->8` (`codeLenInByte 4288->4352`, `_e64` encoding of 8 `v_cmp_lt_f32` + `v_cndmask_b32` pairs replacing 8 `v_max_f32 x,x` + `v_max_f32 0,x` pairs), `0L/0S`.
  - `engine/src/nemochonk/pack/nemochonk_dsa_mqa.cu` — relative include; wired `relu` in `dev::dsa_indexer_block_ub_kernel` and host `block_ubs` loop, `score_is_better` in `HeapEntry::operator>`, `block_ubs` sort, and heap replace, `should_prune_block_ub` with `IndexerConfig{}.prune_slack` (`1e-4f`, keeping `top_heap.size() >= topk` empty-heap guard), and `dot_f32(..., split_d)` (+ `relu` in `dsa_lightning_select_topk` with reusable `ik_f` buffer, and `dot_f32` in `mqa_latent512_chunk64_attend`). Kept `fmaxf`/`fminf`, host `std::max`/`std::min`, `envelope_block_upper_bound_f32`, and `relu_weighted_score_f32` local because `max_f32`/`min_f32` diverge from `fmaxf`/`fminf`/`std::max`/`std::min` on NaN/`-0.0f` and `relu_weighted_score_f32` uses `f32_fma` (`fmaf`) instead of non-FMA multiply-add. On `gfx1030`, `dsa_indexer_block_ub_kernel` shows `Sel 3->4` (exact same `716B`, `17 VGPR`, `21 SGPR`, `16 Wv`, `0 Scr`), `0L/0S`.
  - Note for future tuning: `relu(x)` (`(x > 0.0f) ? x : 0.0f`) lowers to `v_cmp_lt_f32` + `v_cndmask_b32` on `gfx1030` (100% bit-exact for NaN/sNaN/`-0.0f`), adding `+4B` vs `v_max_f32_e32` when inputs are already quieted (e.g. `v_dot2c_f32_f16` in `k_idx_score`). No changes made to `sparse_indexer.hpp`.

## Shared Math

All three real sparse-attention indexer families follow the same 4-stage pipeline:

1. **Key prep / pooling (optional)** — compress `block_stride` tokens into one pooled index key, apply weighted RMSNorm (`val * rsqrt(sumsq / idx_dim + eps) * gamma`), optionally apply partial RoPE (`n_rot` dims).
2. **ReLU-weighted dot score** —
   - Unweighted: `score(k) = sum_{h=0..H-1} relu(q_h . k)`
   - Weighted: `score(k) = sum_{h=0..H-1} (w_h * w_scale) * relu(q_h . k)`
   - Optional additive bias + finite tail bias (`1e9f`) + causal mask (`-INF` for `g >= causal_pool_limit`).
3. **Order-preserving float -> `uint32_t` key** — IEEE-754 bijection mapping total float order onto unsigned integers (with optional NaN -> `0u` and `-0.0f` -> `+0.0f` normalization).
4. **Top-k selection + block-stride emit** — bypass when total entries `<= k_target`; otherwise 4-pass 8-bit MSB radix select (or bounding-envelope pruned min-heap), deterministic tie-break (higher score wins, ties break to lower index), ascending block/token output expansion.

## Per-Family Audit Matrix

| Axis | QSA (`native_qsa_indexer.{hpp,cu}`, `native_qsa_score.cu`, `qsa_select.cu`) | Hy4Flash IndexPool (`hy4_indexer.hip.h`) | Nemochonk DSA (`nemochonk_dsa_mqa.cu`, `nemochonk_kernels.cu` was nc_kernels.cu, `ncx/ncx_dsa_prefill.cuh`) |
| --- | --- | --- | --- |
| Geometry | `dim=128`, `H=4`, `R=4`, `n_rot=64` | `dim=128`, `H=16`, `R=4`, `n_rot=64` | configurable (`dsa_topk=2048`), page/envelope `16`, `nope=true` |
| Key storage | F16-rounded raw expanded to F32 `tail[3,128]` + spare `dead[128]` | FP16 `iv|ig` `[ctx][256]`, FP16 `pooled[ctx/4][128]` | FP8_E4M3 `ik_fp8` + FP8 min/max envelope (`pack`); BF16 (`ncx`/prefill) |
| Pooling | Arithmetic mean of 4 rows (`__fadd_rn`, `0.25f * sum`); cell 0 repeated 4x for spare | Softmax-gated: `softmax(ig + ape) * iv` over 4 rows (plus tree-8 ancestor variant) | None (token-level keys); 16-token min/max envelope for pruning |
| RoPE layout | `SplitHalfLow` dims `0..63`, IMRoPE + optional YaRN/table; spare at pos `0` | `InterleavedHigh` dims `64..127` at `4*g` (keys) and `p0+t` (queries) | `None` (`nope = true`) |
| Score weights | `Unweighted` (`w_scale = 1.0`) | `Weighted` (`hw[t][h] * hscale`) | `Weighted` (`w_h * (1 / sqrt(H * D))`), signed `w_h` allowed |
| Tail / causal bias | Optional `bias[row]` + `+1e9f` on partial final block | `-INF` for `g >= (p0 + t) / 4` | Visibility mask (`causal_mask_8x8` / tree prefix); envelope pruning slack `1e-4f` |
| Precision / arch | TF32 MMA (sm_80+), FP32 FMA (`sm_75` / `qsa_select.cu`) | Packed `half2` `h2_dot_f32` (`v_dot2_f32_f16` on HIP) | FP32 / BF16 MMA (sm_80+) / `v2f16` `fdot2` (RDNA2 `gfx1030..1032`); dual-half `split_d` when `kv_len > 32768` |
| Order key | `order_key`: normalizes `-0.0f` and maps `NaN -> 0u` | `f2key`: raw bit-flip bijection (no NaN/`-0` guard) | Exact `float` compare + lower-index tie-break |
| Selection & emit | 4-pass 8-bit radix select, **cell-weighted** (`R` or partial remainder), ascending emit | 4-pass 8-bit radix select, **unit-weight** pools (`n_top`), ascending emit + own partial group `4*grp..pos` | Sort 16-tok blocks by exact interval UB desc, prune dominated blocks, min-heap top-k, sort ids ascending |

## Glimmer Audit Finding

No sparse-attention KV indexer exists in `engine/src/glimmer15/`.
The only `topk` symbols (`k_topk16` in `glimmer_kernels.cuh` and `selector_topk = 16` in `glimmer_model.hpp` / `glimmer_drafter_gguf.hpp`) implement DFlash speculative-drafter vocab-logit top-16 candidate selection (warp-ballot insertion sort), not sparse attention indexing.

## `IndexerConfig` Knobs

- `weight_mode`: `Unweighted` vs `Weighted`
- `pool_mode`: `MeanPool` vs `SoftmaxGated` vs `None`
- `rope_layout`: `None` vs `SplitHalfLow` vs `InterleavedHigh`
- `tail_bias_mode`: `None` vs `ForceLastPartial`
- `normalize_neg_zero_nan`: `true` (`order_key`) vs `false` (`f2key`)
- `append_own_group`: append trailing partial group tokens `[n_full*R, n_tokens)` after unit-weight pool selection
- `split_d_accum`: dual-half FP32 dot reduction for long-context numerical hygiene
- `prune_slack`: additive margin for `should_prune_block_ub`
