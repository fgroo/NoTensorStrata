release: release-20261229

Notes: Major structural, dual-OS runtime, and launcher release (squashed from `release-20261224` `8ecb60a54`, superseding `release-20261228-preview`). **Cold upgrade required** — directory layout, `schema_version: 2` configs, `NOTENSOR_STATE_DIR` (`~/.notensor`), serve/control modules, and 6-arch hermetic TheRock `shell5-v3` runtimes (Linux `lib=4fa9e3aad700c2a0`, Windows `lib=b0762f57bc844fff`) all changed together. Do NOT hot-swap a single engine binary across this release.

Cold upgrade steps:
1. `notstrata stop`
2. `git pull --ff-only` (or unpack the release archive)
3. `notstrata migrate --check && notstrata migrate --apply` (creates `.bak-migrate-*` backups)
4. `./setup.sh --check` (Linux) or `.\setup.cmd -Check` (Windows)
5. Install the 6-arch prebuilt bundle for your OS (or rebuild), then start via `notstrata <mode>` or `notstrata ui`

Highlights (RX 6800 16 GB, Ryzen 7 5800X3D, 64 GB DDR4, hermetic TheRock 10.4.0 `shell5-v3`, official sampling, zero prefix reuse on fresh runs, 128+ generated tokens):
- **Qwen4-35B-A3B (`q40`, `GSQ3XXS`, DFlash2, `nvfp4` KV):** `STRATA_RDNA2_SDOT4_DENSE=256` default ON (`-43%` mean KL vs FP16) + `STRATA_VERIFY_PRECAPTURE` (`48 ms`, `0.03%` jitter) + pinned double-buffered `d_hist` async copy (`82f77ce08`, Windows `other` `-87%` to `-93%`).
  - Linux (`lib=4fa9e3aad700c2a0`, `512` tok, official sampling, `ce0728c0c`, `r=1024`): **2,242.8 / 2,317.2 / 2,373.6** PP (`5.6/8.8/18.9K`), **127.8 / 110.8 / 119.0** dec (`99.5–99.9%` hit, `other 0.01 ms/w`); `r=2048`: `1,720.7/1,899.0/2,083.5` PP, `121.2/106.1/110.1` dec; 20/20 needle ladder to 200K.
  - Windows 11 (`lib=b0762f57bc844fff`, `--vram-reserve-mib 2048`, `--ple-io mmap --prefill auto:16384`): **2,133.5–2,145.8** (3.6K) / **2,490.2–2,504.7** (15.2K warm `HAGS=2`; `2,380.5` `HAGS=1` first-touch) PP, **134.3–135.7** (3.6K hot) / **105.7–113.4** (15.2K) dec, `0` `error 719`.
  - **UD3.5-IQ3_XXS (`local_only=True`) & BF16 engram default:** added `models/qwen4/quants/unsloth_ud35_iq3_xxs.cuh` with RDNA2 `Q4_K` `expdec_down16` row-streaming (`167 → 77 VGPR`, `5 → 12` waves/SIMD, `0` spills); BF16 engram is now the default for **all Qwen4 quants** across labs (`Q8_0` for all Qwen3.8-FN quants). Live `q40-1m` smoke passed on both Linux (`116.7–120K ctx`, `108.8–114.6 tok/s`, `123.9` peak) and Windows (`6,800` slots, `2,102 MiB` free, `83.7 tok/s` cold, `tool_calls` OK, `0` `error 719`).
- **Qwen3.8-Flash-Next (`q38`, `UD-IQ1_S` + `Q8_0` engram, MTP `q2_0`, `nvfp4` KV + `kvr=32K`):** fixed `STRATA_L3_LOOKAHEAD` default mismatch (`0`, ~2× decode).
  - Linux (`lib=4fa9e3aad700c2a0`, `512` tok, official sampling, `ce0728c0c`, `auto:8192`, `r=2048`, `pf=0`): **926.8** (`8.1K`) / **1,133.5** (`20.3K`) PP, **51.7 / 52.9** dec (`6,071` slots, `76.8–80.0%` hit, `other 0.01 ms/w`); `pf=0.3` regressed Linux decode (`43.5 / 45.3`).
  - Windows 11 (`lib=b0762f57bc844fff`, `--pcie-frac 0.3`, `STRATA_VERIFY_DEVICE_HITS=1`, `--prefill auto:8192`): **1,017.4** (6.2K) / **1,099.8** (19.3K) PP (`pf=0`: `1,043.1 / 1,112.6`), **63.0** (6.2K) / **71.8** (19.3K) dec (`CPU 12.25 / 11.36 ms/w`, `-1.61 ms/w` @ `6.2K`), `0` `error 719`.
- **Muse Glimmer 1.5 30B (`glimmer15`, `W8_SDOT4=256` + `BF16_MMVF=1`, `q4_0` KV, `cache_prompt=0`):**
  - Linux `FQ4-hybrid` (`13.91 GiB`, `512` tok, `cache_prompt=0`, chat `effort=low`): **451.3 / 291.8 / 287.9** PP (`2.6/7.9/18.4K`), **24.8 / 22.8 / 21.0** dec off.
  - Linux `IQ2_XXS` (`9.98 GiB`, `512` tok, `cache_prompt=0`, chat `effort=low`): **450.2 / 384.8 / 313.8** PP (`2.6/7.9/18.4K`), **27.9 / 26.3 / 23.9** dec off.
  - Windows 11 `IQ2_XXS` (`9.98 GiB`, `lib=b0762f57bc844fff`): **470.2** (1.7K) / **319.8** (16.9K) PP, **24.1** (`tau=2.794`) / **21.8** (`tau=1.071`) dec off, `0` `error 719`.
- **NemoChonk-Nano 95B-A7B (`nemochonk`, `Ultra-trunk-MX` + `DMTP-5`, `q8_0` KV, `RDNA2_HHS=1` + `R2_SDOT4=3`):**
  - Linux (`reused=0`, `512` tok): **770.9** (4K cold) / **965.7** (16K cold, `120.02 GiB / 16.77 s = 7.16 GiB/s` PCIe) PP; **64.7 / 62.8** dec off (`32K` cold `907.9 PP`, lookup-heavy dec excluded), `13.31–13.98 GiB` VRAM.
  - Windows 11 (`lib=b0762f57bc844fff`, smart `42 GiB` pin cap, `0.21 GiB` pageable): **909.7** (4K cold) / **946.6** (16K cold, `120.36 GiB / 17.13 s = 7.03 GiB/s` PCIe) PP; **37.0 / 40.0** dec off, `0` `error 719`.
- **Inkling-2-Mini (`inkling2mini`, `GSQ-RCO-IQ3_XXS`, unified `strata-inkling2mini`, `Q8_G32` + auto-`dflash2.safetensors`):**
  - Linux `--serve` chat (`reused=0`, `512` tok): **471.3** (`4.0K`) / **438.9** (`11.7K`) / **396.6** (`23.9K`) PP, **65.0 / 45.5 / 42.6** dec off (`54–76%` acc).
  - Windows 11 `--serve` (`lib=b0762f57bc844fff`, `--chunk 1024`, `52`-row V2 table): **474.3** (2.7K) / **433.1–451.0** (10.2K) PP, **53.3 / 45.3–49.3** dec off (`--draft auto` / DFlash2), `0` `error 719`.
- **Architecture, launchers, Windows fixes & diagnostics:** 360 forwarding shims retired into `models/{qwen4,qwen38fn,glimmer15,nemochonk,inkling2mini}/` and `quant/kernels/`; unified `NOTENSOR_STATE_DIR` + `schema_version: 2` configs; web launcher (`notstrata ui|webui|launcher`) with Qwen4 **quant switcher** and `strict_parity` preset precedence fix; WinForms `NoTensorStrataLauncher` with all 4 catalog presets wired outside `isQwen`; Windows BSOD-safe sample configs (`STRATA_VERIFY_ASYNC_LAUNCH=0`, `auto:16384`, `pcie_frac=0`); `package-artifacts.ps1` `therock_pin` fix (`lockObj.pin_id`); all 5 Windows `b0762f57bc844fff` V2 rocBLAS tables + `models/*/tables/` mirrors committed (`d0919251e`); read-only Windows WDDM / `error 719` checks in `notstrata doctor` (`windows_wddm_doctor.py`); `SUPPORTED-HARDWARE.md` shipped; `<picture>` light/dark `docs/lisa-su-portrait{,-dark}.svg`.

Honesty notes:
- **Cold upgrade required** from `release-20261224` (`NOTENSOR_STATE_DIR`, `schema_version: 2`, `shell5-v3`).
- **Windows desktop notes:** `glimmer15` `FQ4-hybrid` (`13.90 GiB`) spills past `4K` on `<=16 GiB` Windows desktop (`IQ2_XXS` is the validated desktop posture). Keep System-managed pagefile on `q38`. The `q40-1m` `ud35_iq3_xxs` smoke + single `tool_calls` check passed on Windows `b0762f57bc844fff`, while the full `q40` 20/20 needle ladder and 4/4 tool-call suite have not yet been re-run on Windows `b0762f57bc844fff`. `AMD_DIRECT_DISPATCH=1` hangs and `GPU_MAX_HW_QUEUES=4` cuts `q38` PP `-43%` on Windows RDNA2.
- **Asset commit provenance:** the Windows 6-arch prebuilt bundle is freshly built from `d0919251e` (with `therock_pin: "10.4.0-strata-rdna12-7202007ee"` and all 5 `b0762f57bc844fff` V2 tables); the Linux 6-arch prebuilt bundle carries the validated `ce0728c0c` binaries (built before `fa899c5a5`'s `ud35_iq3_xxs` row-streaming kernel).
- **Experimental / unverified hardware tiers:** NemoChonk `Ultra-trunk-MX` differs from the stock pack at token 0 and its quality is unscored; NemoChonk AVX-512 VNNI+VBMI is compile/logic-verified only; only `gfx1030` is silicon-verified in the 6-arch RDNA1/2 bundles (`gfx1010..1012;gfx1030..1032`; `gfx1031` carries a community table).
- **Glimmer `QUIT` shutdown:** On Linux after 16K runs, `strata-glimmer15` occasionally took `>30s` to exit on `QUIT` (exits cleanly afterwards with no leftover PID).
- **Linux prebuilt built on `glibc 2.44`** (Arch/CachyOS rolling).

## Assets

- **Linux 6-arch runtime bundle (`gfx1010..1012;gfx1030..1032`):** `strata-linux-rdna12-runtime-720007ee-shell5-v3-pkg.tar.zst` — **526,697,506 B (502.3 MiB)**, sha256 `5d9c7f8b1bdfd0ad5988cf8c82c2e138c43a5737962a1ed6a908c1c5cb9561eb` (`librocblas` `4fa9e3aad700c2a0`).
- **Linux 6-arch prebuilt bundle (`gfx1010..1012;gfx1030..1032`):** `strata-linux-rdna12-prebuilt-release-20261229.tar.zst` — **164,258,442 B (156.6 MiB)**, sha256 `c3a123c824831845351cb1d8f17ed6eb518d3fd6c4fe5ddbb0ba040e7e844aa8` (7 binaries incl. `ce0728c0c` `strata-qwen4`/`strata-qwen38fn` + 6 `4fa9e3aad700c2a0` V2 tables; deduplicated, no runtime copy).
- **Windows 6-arch prebuilt bundle (`gfx1010..1012;gfx1030..1032`):** `strata-windows-rdna12-prebuilt-release-20261229.zip` — **416,658,968 B (397.4 MiB)**, sha256 `54a4e1bf84af8ed80800b99378f69300957a44a66b80cc000802c92b157fb3a4` (954 files, 7 exes built from `d0919251e` + 5 `b0762f57bc844fff` V2 tables + shared runtime; `therock_pin: "10.4.0-strata-rdna12-7202007ee"`; zero-`PATH` `install-prebuilt.ps1` verified).
- **Checksums:** `SHA256SUMS.txt` (`363 B`).
