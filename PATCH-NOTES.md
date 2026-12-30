release: release-20261230

Notes: RDNA2/Windows compatibility & verification release (superseding `release-20261229`). Fixes Issue #1 (`gfx1031` RX 6800M / Windows 11): per-arch `gfx1030`/`gfx1031`/`gfx1032` HSACOs + RDNA1 fallback across Qwen4, Glimmer15, and NemoChonk; Windows `gfx1031` `warm_gemm` guard + fail-soft Windows HIP warm-up recovery; `gfx1031` `lib=b0762f57bc844fff` V2 table + `install-prebuilt.ps1` dedup; PowerShell 5.1 ASCII & `doctor --models` fixes; `doctor_cli` Windows paths + `lib=` hash hint; `recommend_q40_pcie_frac()` float schema v2 fix; new `verify-windows.ps1` clean-room gate & `package-artifacts.ps1` table guard; NemoChonk Ultra-trunk-MX default & template logging; `STRATA_PF_OWN_ONLY` build fix.

> **Help catch bugs on other hardware & OSes:** the maintainer mainly uses **Linux and `gfx1030`** (RX 6800) and is doing a lot of catch-up, so many issues on other GPUs, RAM/VRAM sizes, or Windows setups are hard to spot alone. If you hit a bug, please open an **issue or PR** with your exact repro, GPU/OS/driver info, logs, and (if fixing a kernel/tuning issue) parity or benchmark numbers. Contributions like Issue #1 are hugely appreciated!

Upgrade steps (from `release-20261229`):
1. `notstrata stop`
2. `git pull --ff-only` (or unpack the release archive)
3. `./setup.sh --check` (Linux) or `.\setup.cmd -Check` (Windows)
4. Install the updated 6-arch prebuilt bundle for your OS (the Linux `shell5-v3-pkg` runtime tarball `5d9c7f8b...` is unchanged and does not need to be re-downloaded if already installed).
5. Run `notstrata doctor --models <dir>` (Windows users can also run `.\terminal\tools\windows\verify-windows.ps1 -CheckMirrors`), then start via `notstrata <mode>` or `notstrata ui`.

*(Upgrading from `release-20261224` or older still requires a cold upgrade: run `notstrata migrate --check && notstrata migrate --apply` first.)*

What changed since `release-20261229`:
- **Per-architecture RDNA2 HSACOs + RDNA1 fallback (`44e5dfc77`, `9206fcded`):**
  - Shipped per-arch `gfx1030`/`gfx1031`/`gfx1032` HSACOs for `rdna2_sdot4_dense` / NemoChonk W8 `sdot4`, Glimmer FQ4 `sdot4`, and NemoChonk `sdot8` (verified section/ISA-identical to `gfx1030` modulo target metadata).
  - Added per-device architecture caching and clean RDNA1 (`gfx1010..1012`) fallback instead of loading `gfx1030` HSACOs.
  - Added reproducible generators (`tools/codegen/gen_w8_sdot4_hsacos.py`, `gen_rdna2_extra_hsacos.py`) and repo-wide HSACO guard test (`test_all_repo_hsaco_headers_accounted_for()`).
- **Windows HIP warm-up safety (`0e906bffe`, `030cce6dc`):**
  - Skips default BF16 warm-up on Windows `gfx1031` (`STRATA_PREFILL_WARM=1` forces).
  - Fail-soft Windows HIP warm-up probe scope (`gemm_set_warm_probe` / `gemm_take_warm_error`): unexpected sticky or cuBLAS errors during start-up warm-up log a warning and let the first prompt load rocBLAS instead of exiting with code 1. Outside warm-up, error handling stays fail-closed.
- **Windows tooling, tables & schema fixes (`0e906bffe`, `9206fcded`, `030cce6dc`):**
  - Updated `gfx1031` `q4lite` V2 table to `lib=b0762f57bc844fff` (`mp=20`, mirrored in `models/qwen4/tables/` and `terminal/tools/hip/`).
  - `install-prebuilt.ps1` now deduplicates V2 tables by `(arch, os, lib, mp, family suffix)` so 7-char and 12-char filenames never duplicate.
  - `notstrata.ps1` is now pure ASCII (parses cleanly in Windows PowerShell 5.1) and forwards `--models` properly on `notstrata doctor`.
  - `doctor_cli.py` checks Windows `*_windows_build/*.exe` & `*-windows-*.txt` paths for `glimmer15`/`nemochonk`, prints `lib=<sha256[:16]>`, and hints `tune_rocblas_v2` when no exact table matches.
  - `recommend_q40_pcie_frac()` returns `float` (`0.0` / `0.3`) instead of strings so schema v2 validation passes.
  - Added `terminal/tools/windows/verify-windows.ps1` (PS 5.1 parse/ASCII, table & mirror identity, `os.name == "nt"` Python contracts, clean-room stripped-`PATH` zip install + upgrade dedup test) and hardened `package-artifacts.ps1` (refuses external `-TablesDir` without `-AllowExternalTables`, enforces uniform `lib=`, `# tuned-on:`, and zero duplicate keys).
- **Opt-in Tier-1 fusions & build fixes (`2cac1653e`, `fd0e84082`):**
  - Staged opt-in RDNA1/2 Tier-1 exact launch-reduction fusions (default OFF).
  - Fixed `STRATA_PF_OWN_ONLY` compilation (`-DSTRATA_PREFILL_MMQ=OFF`).
- **NemoChonk & launcher polish (`21466da39`, `4663dfce7`, `0ae9caed9`, `5a7ae7137`):**
  - Default NemoChonk template switched to `Ultra-trunk-MX` pack.
  - Fixed `STATE_BASE` unbound error under `nounset` on `glimmer15`/`nemochonk` UI preset override paths.
  - Chat template origin & SHA-256 now logged for all non-qwen4 families.
  - `q4_setup.py` handles `OSError` when statting flaky `ntfs3` pack files.
- **Optional NemoChonk chat templates (`4f6b251ee`):** added verbatim `models/nemochonk/tokenizer/chat_template_raw.jinja` and `chat_template_vibe.jinja` with attribution in `models/nemochonk/tokenizer/README.md` (stock `chat_template.jinja` unchanged; kudos to [jackjusko](https://huggingface.co/jackjusko) on Hugging Face).
- **Docs (`0e906bffe`):** added Linux/`gfx1030` hardware-focus & PR guidance note to `AGENTS.md`.

Honest caveats:
- **`gfx1031` / `gfx1032` / RDNA1 (`gfx1010..1012`):** built and compiler/ISA-verified, but not yet run on physical non-`gfx1030` hardware by the maintainer.
- **Perf gap vs community `0.1.96-rdna2` fork on `gfx1031`:** still open (Tier-1 fusions are staged opt-in default OFF; LDS/CU-mode work remains in progress on a separate branch).
- **Windows V2 tables:** `gfx1030` has all 5 tables; `gfx1031` has `q4lite` only (`lib=b0762f57bc844fff`); `gfx1032` and RDNA1 run untuned until contributed via `tune_rocblas_v2`.
- **Previous `release-20261229` benchmarks (RX 6800, `shell5-v3`):** runtime `shell5-v3` is unchanged; Windows prebuilt is built from `030cce6dc`; Linux prebuilt is built from `030cce6dc`/`4f6b251ee` (only `.jinja`/README text changed between `030cce6dc` and `4f6b251ee`).

<!-- ASSETS:BEGIN -->
## Assets

- **Linux 6-arch runtime bundle:** `strata-linux-rdna12-runtime-720007ee-shell5-v3-pkg.tar.zst` — **526,697,506 B (502.3 MiB)**, sha256 `5d9c7f8b1bdfd0ad5988cf8c82c2e138c43a5737962a1ed6a908c1c5cb9561eb` (`librocblas` `4fa9e3aad700c2a0`).
- **Linux 6-arch prebuilt bundle:** `strata-linux-rdna12-prebuilt-release-20261230.tar.zst` — **132,910,925 B (126.8 MiB)**, sha256 `f86411f6f2e66235f5629bbfb3ef40636dc394d68b4fb6e2e98cec7857c4dc80`.
- **Windows 6-arch prebuilt bundle:** `strata-windows-rdna12-prebuilt-20261230-030cce6dc.zip` — **403,820,033 B (385.1 MiB)**, sha256 `34aed6044518aaca2fd05103b61ecfe10deb40d741d23264ee2aeedccb1697f6` (from `030cce6dc`, `librocblas` `b0762f57bc844fff`).
- **Checksums:** `SHA256SUMS.txt` (`365 B`).
<!-- ASSETS:END -->
