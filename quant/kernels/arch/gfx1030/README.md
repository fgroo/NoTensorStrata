# `quant/kernels/arch/gfx1030/` — Tier-1 RDNA 2 (Wave32) Quant Surface

Header-only Tier-1 quant helpers for AMD RDNA 2 (`gfx1030` / `gfx1031` / `gfx1032`, Wave32).

## Files
- [`e2m1_rdna2_t1.cuh`](e2m1_rdna2_t1.cuh) — Thin `namespace strata::quant::arch::gfx1030` wrapper re-exporting [`../../../codecs/e2m1_rdna2.cuh`](../../../codecs/e2m1_rdna2.cuh) with zero duplication, zero STL/heap dependencies, and zero `-fgpu-rdc`.

## Single Copy of Truth
- Codec grids, E2M1 LUTs, MUBUF buffer-resource helpers, BF16 unpack, and Wave32 reductions live in `quant/codecs/` (`e2m1_rdna2.cuh`, `iq_grids.h`, `iq1_grid.h`, `recipe_id.h`). Do **not** copy codec headers into this directory.
- Keep all GPU helpers `__device__ __forceinline__` (or `__host__ __device__ __forceinline__`) inside headers; never split inner-loop GPU helpers across `.cu` TUs with `-fgpu-rdc`.

## Status / Remaining Work
- NemoChonk GGUF decoders live in `models/nemochonk/runtime/nemochonk_gguf_iq.hpp` (wired to `quant/codecs/iq_grids.h`). Family-specific Tier-2 quant slot headers live under `models/<family>/quants/*.cuh`.
