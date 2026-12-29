# `quant/kernels/` — Tier 0 & Tier 1 Quant Kernels

3-tier dispatch separates portable reference kernels (Tier 0) from arch-tuned kernels (Tier 1) and model/recipe overrides (Tier 2 under `models/<family>/quants/`).

## Layout
| Tier | Directory | Contents | Original shim path (no CMake change) |
|---|---|---|---|
| **Tier 0** | `generic/` | `generic.hpp`, `act_ref.cpp`, `dot_generic.cpp` (portable C++ fallback + parity oracle) | `engine/src/quant/{generic.hpp,act_ref.cpp,dot_generic.cpp}` |
| **Tier 1** | `arch/avx2/` | `dot_avx2.cpp`, `act_avx2.cpp`, `q8k_avx2.inc`, `sk_codecs_avx2.cpp` | `engine/src/quant/x86/*avx2*` |
| **Tier 1** | `arch/avx512/` | `dot_avx512.cpp`, `act_avx512.cpp`, `sk_codecs_avx512.cpp` | `engine/src/quant/x86/*avx512*` |
| **Tier 1** | `arch/neon/` | `tier_common.hpp`, `dot_neon.cpp`, `act_neon.cpp`, `arm_{helpers,tables,act,dots}.inc` | `engine/src/quant/arm/*` |
| **Tier 1** | `arch/gfx1030/` | `e2m1_rdna2_t1.cuh` (thin wrapper over `quant/codecs/e2m1_rdna2.cuh`), `README.md` | — |

## Notes
- Shared core dispatch, metadata, dequantizers, S_K base/dispatch, and AVX1-only files remain under `engine/src/quant/` (`internal.hpp`, `registry.hpp`, `types.cpp`, `dequant.cpp`, `dispatch.cpp`, `isa.cpp`, `selfcheck.cpp`, `sk_codecs.cpp`, `sk_codecs_base.cpp`, `sk_dispatch.cpp`, `sk_tiers.hpp`, `UPSTREAM.md`, `x86/{tier_common.hpp,dot_avx.cpp,act_avx.cpp,q8k_avx1.inc,x86_helpers.inc,x86_act.inc,x86_dots.inc}`).
- Thin forwarding shims stay at `engine/src/quant/**` until Phase 5 cleanup so all existing CMake targets and per-TU compiler flags (`-ffp-contract=*`, `-mavx*`, `-march=armv8.2-a+...`) continue working without drift.
- Codec layouts/grids remain strictly single-copy under `quant/codecs/`.
