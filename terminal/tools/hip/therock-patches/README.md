# TheRock Patch Set (`therock-patches/`)

All promoted patches (`01`–`07`, including `05b`) are pinned by exact path and SHA-256 in the repository-root [therock.lock.json](../../../../therock.lock.json). Keep their paths stable so `build_therock.py`, `setup.cmd`, and CI validate them without breakage.

## Promoted Patches (Locked in `therock.lock.json`)

| # | File | Shell Layer | Target Repo | SHA-256 (first 16) | Purpose / Evidence |
| --- | --- | --- | --- | --- | --- |
| `01` | `01-therock-hipblaslt-client-flag.patch` | Build | `.` | `8fa67cec271cedfa` | Disable `hipBLASLt` test client when `THEROCK_BUILD_TESTING=OFF`. |
| `02` | `02-rocm-libraries-amdisa-cstdint.patch` | Build | `rocm-libraries` | `59a44d779e658901` | Add `<cstdint>` in `amdisa_structures.h` for GCC 15/16. |
| `03` | `03-rocm-systems-host-defines-noinline.patch` | Build | `rocm-systems` | `4cac810f9bfcebeb` | Guard `__noinline__` in `host_defines.h` for GCC/Clang host builds. |
| `04` | `04-amd-llvm-clang-codegenoptions-qualify.patch` | Shell 4 | `compiler/amd-llvm` | `40f57dcf9ed4d660` | Qualify `clang::CodeGenOptions` for MSVC/Windows builds. |
| `05` | `05-rocm-libraries-rocblas-skinny-m-gfx1030.patch` | Shell 5 | `rocm-libraries` | `444d961f00e6ea79` | `gfx1030` skinny-`M` `fdot2` + `B_BATCH=4` `M=1..16` + `slc=1` `lm_head` fast path (`STRATA_ROCBLAS_SKINNY_M=0\|1\|2`). Matches `lab/wave28-shell5-v2/` (`WIN`). |
| `05b` | `05b-rocm-libraries-rocblas-skinny-m-gfx1030-v3-delta.patch` | Shell 5 | `rocm-libraries` | `d2cb7f0d22ece022` | Shell 5-v3 delta on `#05`: RDNA1+2 HHS/HS/BB/BS_HPA skinny-`M` + dense `128x64` + strided/ptr-batched + L2 `slc=1`. Matches `lab/wave35-shell5-v3/` (`WIN`). |
| `06` | `06-rocm-systems-clr-event-timeout-fix.patch` | Shell 3 | `rocm-systems` | `4b4d692daaa3272d` | Fix `hipEventBlockingSync` bitmask check and `kTimeout4Secs` (`4 ms -> 4 s`). Matches `lab/wave25-shell3-clr-fix/` (`WIN`). |
| `07` | `07-rocm-systems-clr-adaptive-wait-and-pin.patch` | Shell 3 | `rocm-systems` | `518b1a2e91ee8dfc` | CLR adaptive wait, per-event IRQ, 1 MiB RDNA2 pin threshold, WDDM `pinnedMems_` cap 64 + ROCr `HSA_INTERRUPT_SPIN_US`. Matches `lab/wave35-shell5-v3/` (`WIN`). |

## Staged / Not Yet Promoted (Excluded from `therock.lock.json`)

None — all patches through `#07` (`shell5-v3-pkg`) are promoted. Both Linux (`5d9c7f8b...`) and Windows (`54a4e1bf...`, `d0919251e`) are pinned to `release-20261229` in `therock.lock.json`; all 5 Windows `b0762f57bc844fff` `.txt` tables (and `models/*/tables/` mirrors, replacing `1b5926c5e7aaf848`) are committed in `d0919251e`.

See [docs/therock/README.md](../../../../docs/therock/README.md) for the full Shell 4 → 3 → 5 map and [docs/therock/EXPERIMENTS.md](../../../../docs/therock/EXPERIMENTS.md) for dist hashes and lab history.

## Verification

```bash
# Verify patch SHA-256 values against therock.lock.json before rebuilding.
```
