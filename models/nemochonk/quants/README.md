# `models/nemochonk/quants/` — Tier-2 Quant Slots

**Today:** the slots exist and are documentation include-hubs — `STATUS.md` is the per-quant
optimization-state matrix (state, kernels, env toggles, evidence); the slot headers
(`stock_ultra.cuh`, `gsq_rco_iq3_xxs.cuh`, `stock_mxfp4.cuh`) include the kernel files that implement
each served path and document its env defaults (the defaults themselves stay in the launcher /
model.json). Tier-2 dispatch is still unwired (`engine/include/strata/core/dispatch_stats.hpp:141`
names these exact paths as the missing_tier2 hint); nothing compiles the slots (no build glob reaches
`models/*/quants/`). The per-quant slot workflow below is unchanged.

No Tier-2 specialization dispatch exists yet: until the dispatch wiring ships, serves resolve through
Tier 1 (`quant/kernels/arch/<arch>/`) and Tier 0 (`quant/kernels/generic/`) exactly as before — the
slot headers assert presence, they do not route.

## Slot Naming Rule

```text
models/nemochonk/quants/<recipe>_<quant>.cuh
```

Examples (when authored): `gsq_rco_iq3_xxs.cuh`, `mxfp4_ultra.cuh` (note: `mxfp4_ultra` is reserved for future pack specialization; canonical GGUF fingerprinter IDs are listed below).

## Canonical `recipe_id` Values

From `quant/codecs/recipe_id.h`:
- `stock`
- `gsq_rco` (observed baseline: `NemoChonk-Nano-95B-A7B-Ultra.strata`; sibling GGUF `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` fingerprinted as `gsq_rco`)
- `unsloth`
- `demonquants`
