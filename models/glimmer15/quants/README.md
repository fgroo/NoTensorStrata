# `models/glimmer15/quants/` — Tier-2 Quant Slots

**Today:** the slots exist and are documentation include-hubs — `STATUS.md` is the per-quant
optimization-state matrix; the slot headers (`stock_fq4.cuh`, `unsloth_iq2_xxs.cuh`) include the
family-local kernel headers behind each served quant. Tier-2 dispatch is still unwired
(`engine/include/strata/core/dispatch_stats.hpp:141` names these exact paths as the missing_tier2
hint); nothing compiles the slots (no build glob reaches `models/*/quants/`). The
per-quant slot workflow below is unchanged.

No Tier-2 specialization dispatch exists yet: until the dispatch wiring ships, serves resolve through
Tier 1 (`quant/kernels/arch/<arch>/`) and Tier 0 (`quant/kernels/generic/`) exactly as before — the
slot headers assert presence, they do not route.

## Slot Naming Rule

```text
models/glimmer15/quants/<recipe>_<quant>.cuh
```

Examples (when authored): `unsloth_iq2_xxs.cuh`, `gsq_rco_iq2_s.cuh`, `demonquants_iq2_xxs.cuh`.

## Canonical `recipe_id` Values

From `quant/codecs/recipe_id.h`:
- `stock`
- `gsq_rco` (note: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf` recorded in baseline notes)
- `unsloth` (observed baseline: `Muse-Glimmer-1.5-30B-IQ2_XXS.gguf`)
- `demonquants`
