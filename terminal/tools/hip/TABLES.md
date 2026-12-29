# Tuning Tables Index (`terminal/tools/hip/`)

`terminal/tools/hip/*.txt` holds 35 tuning tables in the dev tree (26 in the public release tree — the 9 historical `rocBLAS` tables below are dev-only). Do not delete the mirrored 12 files — CI (`.github/workflows/strata-port-ci.yml`), `build_therock.py`, `model_state.py`, `docs/arch/AMD_HIP.md`, and `engine/src/core/amd_community_test.cpp` reference them here.

## Mirrored Canonical RDNA2 Tables (12 — Verified Byte-Identical)

Enforced by `python3 tools/checks/check_tables_sync.py`:

| `terminal/tools/hip/` Table | Canonical Mirror |
| --- | --- |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-glimmer.txt` | `models/glimmer15/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows-glimmer.txt` | `models/glimmer15/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-inkling.txt` | `models/inkling2mini/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows-inkling.txt` | `models/inkling2mini/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-nemochonk.txt` | `models/nemochonk/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows-nemochonk.txt` | `models/nemochonk/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-q4lite.txt` | `models/qwen4/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-q4lite-ext.txt` | `models/qwen4/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows-q4lite.txt` | `models/qwen4/tables/` |
| `gfx1031-rocblas-5.10.0.cd3e9b12c61-dirty-windows-q4lite.txt` | `models/qwen4/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty.txt` | `models/qwen38fn/tables/` |
| `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows.txt` | `models/qwen38fn/tables/` |

## Legacy & Non-RDNA2 Tables (23 in dev / 14 non-RDNA2 in release)

- **Historical `rocBLAS` tables (9):** `gfx1030-rocblas-5.10.0.bbbcf44c3-q4lite.txt`, `5.2.0.dabb6df2b98-dirty{,.bench-dump}.txt`, `5.4.0.ad84daa81c.txt`, `5.6.0.8d1ae90e.txt`, `5.8.0{,-q4lite}.txt`, `7.2.4.txt`, `gfx1031-rocblas-5.8.0.efafc1c1.txt`.
- **RDNA3 / RDNA3.5 / RDNA4 `hipBLASLt` tables (14):** `gfx1100-hipblaslt-{100100,100200,100202,100401,100500}.txt`, `gfx1103-hipblaslt-100401.txt`, `gfx1150-hipblaslt-{100401,100500}.txt`, `gfx1151-hipblaslt-{100400,100401,100500}.txt`, `gfx1200-hipblaslt-100202.txt`, `gfx1201-hipblaslt-{100202,100500}.txt`.

When re-tuning any table on a new `librocblas.so` hash, update **both** copies together; `check_tables_sync.py` fails immediately on drift.
