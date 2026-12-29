# `models/inkling2mini/quants/` — Tier-2 Quant Slots

**Today:** the slots exist and are documentation include-hubs — `STATUS.md` is the per-quant
optimization-state matrix; the slot headers (`unsloth_q2_k_xl.cuh`, `unsloth_iq1_s.cuh`,
`gsq_rco_iq3_s.cuh`) include the family's own HIP/CUDA kernel files behind each served quant. Tier-2
dispatch is still unwired (`engine/include/strata/core/dispatch_stats.hpp:141` names these exact
paths as the missing_tier2 hint); nothing compiles the slots (no build glob reaches
`models/*/quants/`). The per-quant slot workflow below is unchanged.

No Tier-2 specialization dispatch exists yet: until the dispatch wiring ships, serves resolve through
Tier 1 (`quant/kernels/arch/<arch>/`) and Tier 0 (`quant/kernels/generic/`) exactly as before — the
slot headers assert presence, they do not route.

## Slot Naming Rule

```text
models/inkling2mini/quants/<recipe>_<quant>.cuh
```

Examples (when authored): `unsloth_iq1_s.cuh`, `unsloth_q2_k_xl.cuh`.

## Canonical `recipe_id` Values

From `quant/codecs/recipe_id.h`:
- `stock`
- `gsq_rco`
- `unsloth` (observed baseline: `inkling-2-Mini-UD-IQ1_S.gguf`)
- `demonquants`
