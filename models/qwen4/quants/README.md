# `models/qwen4/quants/` — Tier-2 Quant Slots

**Today:** the slots exist and are documentation include-hubs — `STATUS.md` is the per-quant
optimization-state matrix; the slot headers (`unsloth_iq3_xxs.cuh`, `unsloth_ud35_iq3_xxs.cuh`,
`gsq_rco_iq3_xxs.cuh`, `unsloth_iq4_xs.cuh`) document the shared EXPDEC path each served quant rides and the launcher's q40
env contract. Tier-2 dispatch is still unwired (`engine/include/strata/core/dispatch_stats.hpp:141`
names these exact paths as the missing_tier2 hint); nothing compiles the slots (no build glob reaches
`models/*/quants/`). The per-quant slot workflow below is unchanged.

No Tier-2 specialization dispatch exists yet: until the dispatch wiring ships, serves resolve through
Tier 1 (`quant/kernels/arch/<arch>/`) and Tier 0 (`quant/kernels/generic/`) exactly as before — the
slot headers assert presence, they do not route. (UD-IQ2_S / GSQ IQ2_S are parity-only, not served —
no slots for them; see STATUS.md.)

## Slot Naming Rule

```text
models/qwen4/quants/<recipe>_<quant>.cuh
```

Examples (when authored): `gsq_rco_iq3_xxs.cuh`, `unsloth_iq2_xxs.cuh`.

## Canonical `recipe_id` Values

From `quant/codecs/recipe_id.h`:
- `stock`
- `gsq_rco` (observed baseline: `trunk40-gsq3xxs.gguf`)
- `unsloth`
- `demonquants`
