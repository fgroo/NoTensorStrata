# Windows (AMD HIP via TheRock) - build, run, tune, sync

Status: **`release-20270101` 6-arch Windows bundle pinned** (`770a8a33...`, built at `030cce6dc`, `lib=b0762f57bc844fff`) — verified on
RX 6800 (`gfx1030`, Windows 11 26300, Adrenalin 32.0.21045, `--vram-reserve-mib 2048`, `0` `error 719`). All 6 Windows V2
tables (5 `gfx1030` families + contributor `gfx1031` `q4lite`) are packaged in the 6-arch (`gfx1010..1012;gfx1030..1032`) bundle.
The machinery: `terminal/tools/windows/`.

## Quick Start (`.\setup.cmd` / `.\setup.ps1`)

The easiest way to check prerequisites, configure TheRock, build missing engines, migrate existing configs safely, and run setup on Windows is the root launcher **`setup.cmd`** (bypasses PowerShell `ExecutionPolicy` automatically):

```powershell
# Interactive guided setup (detects GPU arch, prompts before installing/building/migrating)
.\setup.cmd -Interactive

# Pre-flight check only (Python 3.10+, CMake, Ninja, VS C++ Build Tools, LongPathsEnabled, GPU arch)
.\setup.cmd -Check

# Unattended headless setup + build for ALL detected models (replace D:\Models with your models folder)
.\setup.cmd -Yes -Build -Profile q4_lite -Path D:\Models

# One-time UAC setup for 2 MiB Windows Large Pages (eliminates VirtualAlloc error 1314)
.\setup.cmd -EnableLargePages

# Build all five engine profiles hermetically (or add -Clean / -CheckOnly on build-windows.ps1)
.\setup.cmd -Yes -Build -Profile all

# Opt-in prerequisite install via winget (CMake, Ninja, Git, VS 2022 C++ Build Tools)
.\setup.cmd -InstallPrereqs -Check

# Defer legacy/pre-v2 config backup-safe migration
.\setup.cmd -NoBuild -SkipMigrate -Path D:\Models
```

State lives in `%NOTENSOR_STATE_DIR%` (defaults to `%USERPROFILE%\.notensor-dev` in a dev checkout with `docs\dev-log`, else `%USERPROFILE%\.notensor`).

### Prebuilt Release Artifacts (No Compiler Needed)

If you do not want to install MSVC Build Tools or compile from source, install a **deduplicated, SHA-256-verified Windows RDNA1+2 prebuilt archive** (`engines/`, 5 Windows V2 `rocBLAS` tables, and a single shared `runtime/` containing the 13 DLLs + `bin/rocblas/` + `.kpack/`):

```powershell
# One-command setup directly from a prebuilt release zip
.\setup.cmd -PrebuiltZip strata-windows-rdna12-prebuilt-<ver>.zip -EnableLargePages -Models D:\Models

# Or run the bundled installer standalone from an extracted archive
.\install-prebuilt.ps1 -RepoRoot .
```

The installer verifies every SHA-256 hash in `manifest.json`, unpacks the runtime to `terminal\therock-runtime\` (auto-discovered by `strata_control.therock` with no env vars), stages the 13 runtime DLLs beside each `.exe` via NTFS hardlinks (zero extra disk; copy fallback), and copies any missing Windows V2 `rocBLAS` tables into `terminal\tools\hip\`.

Maintainers can build the archive from a built checkout with:

```powershell
.\notstrata.cmd package-artifacts -Tag <ver> -OutDir "$env:USERPROFILE\.notensor\release-artifacts"
```

### Common Windows Troubleshooting

- **PowerShell `ExecutionPolicy` error:** Always launch via `.\setup.cmd` (runs `powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1`).
- **VS C++ Build Tools not found (`vcvars_env.cmd`):** `vcvars_env.cmd` auto-discovers MSVC via `vswhere.exe` across VS 2022 / 18 (`BuildTools`, `Community`, `Professional`, `Enterprise`). If missing, install with:
  `winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`
  or set `NOTENSOR_VCVARS` to the full path of `vcvars64.bat`.
- **`MAX_PATH` / CMake / Ninja path errors (`LongPathsEnabled`):** Enable Windows long paths in an Admin PowerShell:
  `Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1`
  and keep clones short (e.g. `C:\ns` or under 80 characters).
- **Stale CMake cache after toolchain upgrades:** Pass `-Clean` to `terminal\tools\windows\build-windows.ps1` (or `-CheckOnly` to verify MSVC/CMake/Ninja/TheRock without compiling).
- **WDDM VRAM oversubscription on 16 GB desktop GPUs (`--vram-reserve-mib 2048`):** Keep `--vram-reserve-mib 2048` on Windows desktop cards — lowering to `512` triggered WDDM shared-RAM thrashing on RX 6800 (`nemochonk`: `1,281` → `573` PP; `q38`: `1,120` → `630` PP). For `glimmer15`, `FQ4-hybrid` (`13.90 GiB`) spills at 4K+ when desktop apps hold ~2+ GiB; use `IQ2_XXS` (`9.98 GiB`, `424 PP` at 4K vs `85 PP`) or close GPU-heavy apps.
- **Tight Windows commit limit on `q38` (`31 GiB` arena):** On 64 GB RAM with a small fixed pagefile, `q38` left only `4.7–5.2 GiB` of commit headroom. Set the pagefile to **System managed** (`System > About > Advanced system settings > Performance > Advanced > Virtual memory`).
- **`error 719` (`unspecified launch failure` on `hipMemGetInfo`):** Set `STRATA_SH_STREAM=0` (default on `windows/gfx1030`), confirm pagefile is **System managed**, reboot if the driver is stuck, try toggling `STRATA_WDDM_BUDGET=1` vs `0`, or pass an explicit `--expert-cache <slots>` instead of `auto`.

## 0. `shell5-v3` Multi-Arch Status (verified 29.12.2026, RX 6800 `gfx1030`, `--vram-reserve-mib 2048`, `lib=b0762f57bc844fff`, official sampling, `0` `error 719`)

| Model (quant / posture) | Prefill tok/s | Decode tok/s | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B** (`GSQ3XXS`, DFlash2, `nvfp4`, `--ple-io mmap --prefill auto:16384`) | **2,133.5–2,145.8** (3.6K) · **2,490.2–2,504.7** (15.2K warm*) | **134.3–135.7** (3.6K hot) · **105.7–113.4** (15.2K) | `d_hist` pinned async fix (`other` −93%); `PLE`: `2,386 ms → 0–23 ms`; `*HAGS=2` warm (`HAGS=1` first-touch: `2,380.5`) |
| **Qwen3.8-Flash-Next** (`UD-IQ1_S` NVMe, `mtp-q2_0`, `nvfp4`, `--pcie-frac 0.3`, `auto:8192`) | **1,017.4** (6.2K) · **1,099.8** (19.3K) *(`pf=0`: `1,043.1 / 1,112.6`)* | **63.0** (6.2K) · **71.8** (19.3K) | `DEVICE_HITS=1` + `--pcie-frac 0.3` (`CPU 12.25 / 11.36 ms/w`, `−1.61 ms/w` @ `6.2K`); `auto:8192` (`+29%`); System-managed pagefile |
| **Muse Glimmer 1.5 30B** (`IQ2_XXS`, DFlash Q4_K, `q4_0`, `9.98 GiB`) | **470.2** (1.7K) · **319.8** (16.9K) | **24.1** (1.7K, `tau=2.794`) · **21.8** (16.9K, `tau=1.071`) | `HAGS=1` clean boot; `FQ4-hybrid` (`13.90 GiB`) spills at `4K` on `<=16 GiB` desktop |
| **NemoChonk** (`Ultra-trunk-MX`, `DMTP-5`, `RDNA2_HHS=1`, `R2_SDOT4=3`, `42 GiB` pinned) | **909.7** (4K cold) · **946.6** (16K cold) | **37.0** (4K) · **40.0** (16K) | `PAL_SDMA=1`, `WDDM_BUDGET=0`, `0.21 GiB` pageable (`7.03` 16K / `7.39` 4K GiB/s PCIe) |
| **Inkling-2-Mini** (`GSQ-RCO-IQ3_XXS`, auto-DFlash2, `Q8_G32`, `--chunk 1024`) | **474.3** (2.7K) · **433.1–451.0** (10.2K) | **53.3** (2.7K) · **45.3–49.3** (10.2K) | `--chunk 1024` (`+12.3%` PP @ `2K`); `52`-row V2 table loaded (`35` tuned) |

**Measured A/B findings (`gfx1030`, 63.9 GiB RAM, Adrenalin 32.0.21045):**
- **`HwSchMode=1` vs `2` (HAGS):** Mixed/modest across fresh boots — `HwSchMode=2` cut 1-token graph capture (`q40`: `111 → 33 ms`, `q38`: `451 → 230 ms`), lowered `q40` draft overhead (`3.01–3.37 → 2.08–2.35 ms/w`), and hit `2,504.7` warm `15.2K` PP; `HwSchMode=1` was tied or slightly faster on `q38` (`1,128.6` with fresh 2 MiB large pages), `glimmer` (`470.2 / 24.1`), and `nemochonk` (`930.7 / 38.7`). `windows_scheduler` stays advisory-only and never flips `HwSchMode` automatically.
- **`WinTimerGuard` (`timeBeginPeriod(1)` + `HIGH_PRIORITY_CLASS`) rejected:** Regressed NemoChonk decode `-28%` (`36.8 → 26.4` @ `4K`, `38.9 → 25.2` @ `16K`) despite fewer cycles — removed from `nemochonk_main.cu` and `winmm` dropped.
- **NemoChonk pin cap raised (`22 → 42 GiB` when `>=50 GiB` avail RAM):** Cut pageable experts `20.22 → 0.21 GiB`, lifting `16K` cold PP to `946.6 tok/s` (`0` `error 719`). `PP_CHUNK=8192` regressed decode (`36.8 → 28.4`) and was rejected.
- **`q38` `--pcie-frac 0.3` + `STRATA_VERIFY_DEVICE_HITS=1` (unlike `q40`, which stays `0`):** Because `q38` hits `80–85%` VRAM (`5.2–5.7` CPU experts/layer-window) vs `q40`'s `98–99.5%`, offloading `1.1–1.3` experts/layer to PCIe cut `6.2K` latency `42.24 → 40.63 ms/w` (`−1.61 ms/w` at identical `2.56 tok/w`, `CPU 14.13 → 12.25 ms/w`, `60.6 → 63.0` dec) and hit `71.8` dec @ `19.3K` (`CPU 12.97 → 11.36 ms/w`) for only `−1.1%` to `−2.5%` PP (`1,043.1 → 1,017.4`, `1,112.6 → 1,099.8`). Disabling `DEVICE_HITS` (`pf03_dh0`) regressed decode to `59.5 / 67.3`.
- **Convicted Windows RDNA2 flags (`q38_sweep`):** `AMD_DIRECT_DISPATCH=1` hung (`180.1 s` timeout); `GPU_MAX_HW_QUEUES=4` cut PP `−43%` (`599.5` @ `6.2K`, `866.0` @ `19.3K`); `GPU_MAX_HW_QUEUES=8` (`57.9 / 63.2` dec) was flat/slightly worse; `STRATA_ARENA_PIN_GIB=32` (`31,924 MiB` pinned) slightly hurt PP (`1,020.8 / 1,066.5`), so keep the default `29,695 MiB` cap.
- **Raw PCIe ceiling & 12-config NemoChonk sweep (`nc_sweep`):** `pcie_kcopy_bench` (`HWQ=4/8`; default hung without `GPU_MAX_HW_QUEUES`) hit `13.94–13.96 GB/s` H2D memcpy, `14.11–14.12 GB/s` mapped kernel copy, and `14.20–14.21 GB/s` D2H memcpy (`pcie_h2d_bench` `hipHostMalloc` `13.62–14.08 GB/s` `sync=0`). During `16K` cold prefill, Windows (`120.36 GiB / 17.13 s = 7.03 GiB/s` default; `6.87–7.02 GiB/s` across normal `nc_sweep` runs) matched Linux (`119.3 GiB / 16.94 s = 7.04 GiB/s`), matching cold-PP parity (`909.7 / 946.6` vs `839.1 / 944.3`). Best `nc_sweep` decode configs (official sampling, `128` tok): `cpu7_yield` (`39.8 / 40.3`), `cpu8_pin6` (`37.5 / 40.6`), `cpu7_pin4` (`41.8 / 38.2`), `cpu12_hwq8` (`42.4 / 35.8`); `CPU_INT8=1` (`16K` `31.2–33.1`) and GPU-only `cpu0_gpu` (`24.5–26.5`) were worse (`cpu7_pin6` hit a `0.34 / 3.73 GiB/s` paging outlier).
- **`notstrata doctor` WDDM / `error 719` checks:** Added read-only `windows_wddm_doctor.py` checking TDR timers, shadowing `amdhip64_7.dll` on `PATH`, `STRATA_SH_STREAM=1`, `STRATA_VERIFY_ASYNC_LAUNCH=1`, `STRATA_ARENA_PIN_GIB>8` with `batch>=2`, `STRATA_WDDM_BUDGET=1` double-reserve, `--vram-reserve-mib<1280`, Inkling shared-var file-vs-dir mistake, Glimmer `FQ4-hybrid` spill, `STRATA_PREFILL_AUTO_MAX>=8192` under `<72 GiB` commit limit, and recent logs (`719`, `0x119`, `0xC0000005`, `table unavailable`, `1314`).

### Historical Pass 2 Status (verified 24.12.2026, `lib=1b5926c5e7aaf848`)

All 5 Windows profiles (7 binaries) built hermetically and passed zero-`PATH` DLL-load checks. All Windows V2
deterministic `rocBLAS` tables (`os=windows lib=1b5926c5e7aaf848 mp=30`, `atomics=not_allowed`, 4× bit-det +
row-perm checked) are shipped under `terminal/tools/hip/`:

| Engine / Table | Rows | Sweep Speedup | Live RX 6800 Result (Windows) |
|---|---:|---:|---|
| **Qwen4-35B-A3B** (`windows-q4lite.txt`, `GSQ3XXS`, `--vram-reserve-mib 2048`, `--vision-elastic-mib 1024`) | 108 (90 tuned) | **1.365×** (up to 15.6× small-`T`) | **2,051.3 tok/s** 15.2K PP / **111.8 tok/s** 512-tok dec; real **57.6K PP @ 2,072.5 tok/s** / **35.9K-tok dec @ 143.8 tok/s** (`99.1%` hit, `69.2%` DFlash2 acc, `2,127 MiB` free, 2 MB pages) |
| **Inkling-2-Mini** (`windows-inkling.txt`, `UD-IQ1_S`, `q8=1`) | 52 | **2.122×** | `--bench` **637.5 / 557.6 PP**, **57.8 / 53.5 dec** (+7.2% to +9.9% vs Linux), 3× det EXACT, 96/96 DFlash2 parity EXACT (`97.4` tok/s) |
| **Muse-Glimmer-1.5-30B** (`windows-glimmer.txt`, `FQ4-hybrid` + `drafter.fq4`) | 12 | **1.371×** | Auto-loaded table, **59.41 tok/s** decode (`tau=5.000`, `13.91 GiB`, `STRATA_GLIMMER_BF16_MMVF=1`; `IQ2_XXS` `37.02 tok/s`) |
| **NemoChonk-Nano-95B-A7B** (`windows-nemochonk.txt`, `Ultra.strata` + GSQ-RCO GGUF) | 32 | **1.121×** | `Ultra.strata`: `READY` 57.6 s (`13.72 / 15.98 GiB`, `DMTP-5`), `16/16` tok in `435 ms`. Live `GSQ-RCO-IQ3_XXS` (`37.01 GB`): `READY` 50.9 s (`3,555` hot slots / `7.19 GiB` VRAM, `22.00 GiB` pinned, `14.90 / 15.98 GiB`), `[nemochonk/hhs]` 32-row table, coherent English reasoning verified, `184.4 / 168.6 tok/s` PP, `6.0–6.3 tok/s` dec (initial scalar/FP32 GGUF expert kernels; `sdot4`/grouped/AVX2 optimization next) |
| **Qwen3.8-Flash-Next** (`windows.txt`, `UD-IQ1_S` + `Q8_0` engram, NVMe) | 168 (90 tuned) | — | Suffix-only baseline (`--mtp` absent): `READY` 52.9 s (`3,948` slots = `5.00 GiB` VRAM, `2,076 MiB` free w/ `--vram-reserve-mib 2048` + `1,024 MiB` vision pad, `25.09 GiB` / `100%` non-resident pinned, `1–8` tok HIP graphs): short `37.4 tok/s` dec (`5/23`), fresh `3,114`-tok **684.4 tok/s PP** / `36.2 tok/s` dec, fresh `12,357`-tok **895.8 tok/s PP** / `36.1 tok/s` dec. `pack/qwen38fn-mtp-q2_0` (`q2_0`) is now built + wired (`--mtp` + `--expert-cache-per-layer` in `windows_configs.py`); keep all 3 shards co-located on NVMe for live MTP-on re-bench. |
| **Vision + Video HIP** (`strata-vision-hip.exe` + `ffmpeg`, elastic `1,024 MiB` pad) | — | — | `vision_video_smoke.py` **4/4 PASS** (`READY 9.5 s`, `ELASTIC_RELEASE` `3,151 MiB` free in `0 ms`, `913 MiB` tower): image `3.953 s` @ `128.4 tok/s` (`20/26` acc), video `1.422 s` @ `105.3 tok/s` (`32/61` acc) |

**Unified launcher & hardware-adaptive all-5-model configs:** use `.\notstrata.cmd <q40|q40-512k|q40-1m|glimmer15|glimmer15-128k|nemochonk|nemochonk-512k|nemochonk-1m|ink|q38|emit-configs|enable-large-pages|doctor|stop>` (add `-Admin` to any serve command to relaunch elevated for 2 MiB large pages). Both `.\setup.cmd` (Windows) and `./setup.sh` (Linux) delegate to `strata_control.model_profiles`, generating hardware- and OS-adaptive env flags (never bleeding RDNA2 flags onto RDNA3/RDNA4/CUDA or glibc `MALLOC_*` onto Windows), dynamic VRAM reserve and NemoChonk `--cpu-experts`, dynamically resolved rocBLAS tables, and exact model-card sampling & thinking settings for every family (no penalties on Glimmer/NemoChonk). On Linux, `./setup.sh --tune-ram` audits/applies AMDGPU/VM/THP paging tuning via `sudo notstrata ram tune --apply`.

### `Start-Strata.cmd` & Windows Scheduler Hygiene

Non-CLI users can double-click **`terminal\tools\windows\Start-Strata.cmd`** (zero-flag menu wrapping
`Start-Strata.ps1`, bypassing `ExecutionPolicy` and dispatching through `.\notstrata.cmd`). It displays detected
`*-windows.json` configs across all 5 families (10 presets), shows a live read-only status summary from
`strata_control.windows_scheduler`, offers a `-Admin` relaunch prompt when `SeLockMemoryPrivilege` is present but
unelevated, and exposes `[S]` Scheduler & Doctor Check, `[L]` Enable Large Pages (Admin), and `[X]` Stop Running Engine.

Run the read-only scheduler & OS-hygiene auditor directly at any time (never mutates the registry or power plan):

```powershell
$env:PYTHONPATH = "terminal"
python -m strata_control.windows_scheduler [--json]
```

Checks: `hags` (`HwSchMode` — advisory `"info"` recommending AMD Adrenalin A/B measurement rather than a blind flip),
`power_plan` (`powercfg /getactivescheme`), `long_paths` (`LongPathsEnabled`), `large_pages` (`SeLockMemoryPrivilege`),
`game_dvr` (`GameDVR_Enabled` / `AppCaptureEnabled`), and `commit_headroom` (warns below `1.25x` RAM on `< 64 GiB`
boxes). The same report runs automatically inside `doctor_cli` on Windows (and on any OS with `--windows-scheduler`).

> **Measured binary notes:** `timeBeginPeriod(1)` + `HIGH_PRIORITY_CLASS` was A/B tested on NemoChonk and **rejected**
> (`-28%` decode regression from starving WDDM wakeups); it is not shipped. `HSA_INTERRUPT_SPIN_US` (CLR patch `#07`)
> is Linux ROCr-only. `d_hist` pinned double-buffering (`generate.cpp`) is shipped (`other` −87% to −93%).

**Required Windows vs Linux Qwen4 posture:**
- `STRATA_SH_STREAM=0` (setting `=1` on Windows discrete RDNA2 halves decode `-47%` and bloats graphs `+333 MiB`)
- `STRATA_WDDM_BUDGET=0` on discrete `>=12 GiB` cards (avoids double-reserving the ~800 MiB WDDM haircut on top of `--vram-reserve-mib 2048`)
- `STRATA_ROUTE_RESIDENT=1.25`, `STRATA_ROUTE_RESIDENT_RANKS=6-9`, `STRATA_MTP_MIN_P=0`
- `STRATA_VERIFY_ASYNC_LAUNCH=0` (mandatory on RDNA1/2; `=1` risks `0x119` BSOD and decode loss), `GPU_ENABLE_PAL_SDMA=1`, `--ple-io mmap`, `--prefill auto:16384` (`q40`, `>=56 GiB` RAM) / `auto:8192` (`q38`, `>=56 GiB` RAM), no Linux glibc `MALLOC_*` vars
- Run `run-q40.ps1` / `run-q40-1m.ps1` from an **Administrator** PowerShell after `enable-large-pages.ps1` so Windows keeps `SeLockMemoryPrivilege` (otherwise `VirtualAlloc error 1314` forces 4 KB pages).

**Optional remaining follow-ups:** re-bench `q38` on NVMe with all 3 shards co-located + the newly built `pack/qwen38fn-mtp-q2_0` (`--mtp`), add `sdot4`/grouped/AVX2 kernels for NemoChonk GSQ-RCO GGUF experts (coherent `IQ3_XXS` baseline already verified live) + `draft32k_ids_i32` fallback for `--dmtp5`, and run real-text Inkling parity on Windows with a Linux-exported `tokenizer.hf.json`.

## 1. Why TheRock, not the HIP SDK

AMD's HIP SDK for Windows lists every RX 6000 card as unsupported (the 7.2 matrix: gfx1030 ❌ for runtime and SDK).
**TheRock** - ROCm's open build-and-release pipeline - lets this fork ship a pinned, hermetic RDNA1+2 runtime
(`10.4.0-strata-rdna12-7202007ee` in `therock.lock.json`, `rocBLAS 5.10.0.cd3e9b12c61-dirty`, targeting
`gfx1010..1012;gfx1030..1032`). Floating `whl-next` nightlies and `rocm-sdk` pip installs are deprecated and
rejected by CI parity guards (`terminal/strata_control/build_therock.py`) because they drift
`rocblas_get_version_string()` and break shipped V2 tuning tables. The fork's sources stay ours, and both Linux
and Windows consume the same locked TheRock stack - the only per-stack artifact is the rocBLAS tuning table, see §5.

## 2. Prerequisites

- Windows 11 22H2+, Adrenalin driver, Git for Windows, VS 2022 Build Tools (C++ workload), CMake >= 3.26, Ninja, Python 3.12.
- Pinned hermetic TheRock `10.4.0-strata-rdna12-7202007ee` runtime (no SDK installer, no floating nightly wheels):
  - **Recommended (end users):** install the SHA-256-verified prebuilt archive via
    `.\setup.cmd -PrebuiltZip strata-windows-rdna12-prebuilt-20270101-5120e99ed.zip` (unpacks into
    `terminal\therock-runtime\`, auto-discovered with zero env vars; URL & hash pinned in `therock.lock.json`).
  - **Existing local dist:** set `NOTENSOR_THEROCK_ROOT` (or place it under `NOTENSOR_THEROCK_BASE\<pin_id>`).
  - **Reproduce from source (maintainers):** apply the 8 LF-pinned patches in
    `terminal/tools/hip/therock-patches/` and build via `strata_control.therock_source_build`:
    ```powershell
    $env:PYTHONPATH = "terminal"
    python -m strata_control.therock_source_build --verify-patches --verify-parity
    python -m strata_control.therock_source_build --apply-patches --source-dir <THEROCK_SRC>
    python -m strata_control.therock_source_build --source-dir <THEROCK_SRC> --build-dir <THEROCK_BUILD> --stage-dist <THEROCK_DIST>
    ```
    Keep `rocm-libraries` pinned at `cd3e9b1` (uncommitted patches `#02` + `#05`) so
    `rocblas_get_version_string()` stays `5.10.0.cd3e9b12c61-dirty`. Note that adding patch `#05` shifts
    `rocblas.dll`'s `lib=` SHA-256 prefix away from `1b5926c5e7aaf848`, requiring a V2 table re-sweep before shipping.
  - Verify discovery in a Python venv:
    ```powershell
    py -3.12 -m venv "$env:USERPROFILE\.notensor\.venv"
    & "$env:USERPROFILE\.notensor\.venv\Scripts\Activate.ps1"
    .\setup.cmd -Check
    ```
- **Other RDNA 2 cards** (gfx1031: the RX 6800M and the other Navi 22 parts; gfx1032: the RX 6600 family, incl. the
  6600M / 6650M / 6700S / 6800S notebook SKUs): this guide is written and tested on gfx1030 only. The pinned
  TheRock dist carries all 6 RDNA1+2 targets (`gfx1010..1012;gfx1030..1032`), so either build for your card's
  arch via `-Arch "gfx1030;gfx1031;gfx1032"` (or `STRATA_HIP_ARCHS`), or keep the gfx1030 build and set
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` for the
  serve process (the usual RDNA 2 cross-card switch). Neither route has been run on this project's hardware - a
  report is welcome. The shipped rocBLAS tuning table is per GPU and per rocBLAS build; rocBLAS refuses a table for
  another GPU and runs its defaults (safe, slower) - §5 says how to tune your own.
  **The verification is yours**: build for your card's own arch (or run the gfx1030 fallback), start the serve once,
  and read the startup lines - an empty `strata: HIP [FALLBACK]:` list means no workaround is active; any line names
  what is degraded. Reports back are how a card moves from unvalidated to community-validated (docs/arch/AMD_HIP.md keeps
  the per-arch lists).
- **Notebook cards are identified by exact arch now**: `setup` (and `strata_control.engine_component`) know the
  mobile PCI ids and names (RX 6800M / 6850M / 6700M / 6750M -> gfx1031; RX 6600M / 6650M / 6700S / 6800S /
  W6600M -> gfx1032; RX 7600M / 7600S / 7700S / W7500 -> gfx1102; a bare "Navi 22" id 0x73C3 -> gfx1031), so a
  notebook card is named by what it is instead of "unknown (PCI ...)" and takes the two routes above.
- **Obviously unsupported hardware is refused, not guessed at**: the build pre-flight (`python -m
  strata_control.therock --check-build --arch <arch>`, run by `build-windows.ps1` and `therock_build.sh`
  automatically) refuses Navi 24 (RX 6300 / 6400 / 6500 / W6300-W6500M, gfx1034), the integrated RDNA2 iGPUs
  (Radeon 680M / 660M gfx1035, 610M gfx1036), wave64 GCN/CDNA (gfx9xx) and pre-RDNA GCN (gfx7xx/gfx8xx) with a
  reason; CMake rejects the same list (`engine/cmake/hip_backend.cmake`), and the engine's device check names the
  gfx1030 fallback (`HSA_OVERRIDE_GFX_VERSION=10.3.0`) when a gfx1031/gfx1032 card meets a gfx1030-only binary.
- **The automated Windows build (all engines, hermetic TheRock DLL staging):**
  ```powershell
  .\terminal\tools\windows\build-windows.ps1 -Profile q4_lite      # Qwen4 35B + tune_rocblas_v2.exe
  .\terminal\tools\windows\build-windows.ps1 -Profile flash_next   # Qwen3.8 Flash-Next + strata-inkling2mini
  .\terminal\tools\windows\build-windows.ps1 -Profile glimmer      # Muse-Glimmer 1.5: the single-pass T=16 RDNA2 verify kernels + the IQ2_XXS decode kernel + the adaptive DFlash2 drafter
  .\terminal\tools\windows\build-windows.ps1 -Profile nemochonk    # NemoChonk (strata-nemochonk.exe): the low-VGPR RDNA2 decode experts, hybrid k_w2q, 2-bucket prefill (STRATA_NEMOCHONK_R2_BUCKET=1; legacy NCX_R2_BUCKET)
  .\terminal\tools\windows\build-windows.ps1 -Profile vision_hip   # GPU vision encoder
  .\terminal\tools\windows\build-windows.ps1 -Profile all          # build all five hermetically
  ```
  `build-windows.ps1` dot-sources `build-env.ps1`, runs `therock --check-build`, builds against TheRock (`therock.lock.json` pin `10.4.0-strata-rdna12-7202007ee`), and stages all required DLLs (`amdhip64*.dll`, `rocblas.dll`, `hipblas.dll`, `rocm_kpack*.dll`, `rocblas/library/*.dat`) right beside each `.exe` via `engine/cmake/stage_therock_win.cmake`. Set `STRATA_HIP_ARCHS=gfx1030;gfx1031;gfx1032` to target multiple discrete RDNA2 siblings in one binary.
  - `python -m strata_control.therock --check-build --arch <arch>` refuses unsupported GPUs; the same check runs inside `.\terminal\tools\windows\build-windows.ps1` and `terminal/tools/hip/therock_build.sh` before CMake.
- Large pages for the expert arena (once): run `.\terminal\tools\windows\enable-large-pages.ps1` (self-elevates via
  UAC and grants `SeLockMemoryPrivilege` via `secedit`, no `lanmanserver` dependency; supports `-DryRun`), or set it
  manually in `secpol.msc` → Local Policies → User Rights Assignment → *Lock pages in memory* → add the account that
  runs the serve, then sign out and back in (the grant is a user right, not an elevation; without it the engine's arena
  allocation fails - upstream Strata issue #1412 documents the exact error).
- ffmpeg on `PATH` for video: install it first (`winget install ffmpeg`); the launcher adds the winget links dir.
- Environment: `NOTENSOR_STATE_DIR` (state/configs/logs/venv dir, default `%USERPROFILE%\.notensor`, or `.notensor-dev` in a dev checkout; legacy `NOTENSOR_WIN` honored if explicitly set — see [UPDATE.md](UPDATE.md) to clean up old `C:\notensor-windows`), `NOTENSOR_MODELS` (the models archive;
  the shared NTFS disk is drive `G:` on the Windows box).
- The clone's place: anywhere - the launchers locate this repo from their own position. Only the machine
  things live under `NOTENSOR_STATE_DIR` (venv, logs, posture); the bench scripts take the models root from
  `NOTENSOR_MODELS`.

## 3. Build

`terminal/tools/windows/build-env.ps1` dot-sourced, then the `cmake` block in `terminal/tools/windows/README.md`.
Clang is both the host and the HIP compiler on Windows (`engine/cmake/hip_backend.cmake`); `STRATA_GEOMETRY=q4_lite`
is the Qwen4-35B-A3B shape (the default geometry refuses the gsq3xxs pack: `expert geometry is not whole blocks`).
Targets that build today: `strata` (`q4_lite` and `flash_next`), `strata-inkling2mini`, `tune_rocblas`,
`strata-vision` (CPU), `strata-vision-hip` (GPU, `tools/vision`), `strata-glimmer15`
(`engine/src/glimmer15`, `STRATA_BUILD_MUSE_GLIMMER=ON`), and `strata-nemochonk.exe` (`engine/src/nemochonk/hip`). Both are configure-verified for Windows (0 issues) and
**not yet built there** - §0 is that visit.

## 4. Run

Two things the repo does not carry, on purpose - you provide them:

**The models.** The engine reads the model files (pack, trunk shards, engram table, drafter) in place; there is no
Windows downloader or pack builder yet. Today's path: run the setup once on the Linux side - it downloads and builds
the model folder (the flat layout: the pack, the quant shards, the drafter and the n-gram table directly under
`models/<model>/`) - and point the posture at a copy of that folder. A Windows-only from-zero flow (fetch the pinned
Hugging Face shards, build the packs) is installer work, see §6. Symlinked pack folders do not resolve on Windows
(`WinError 448`) - the posture must name real files.

**The posture.** `run-q40.ps1` reads its serve config from `-Config`, default `%USERPROFILE%\.notensor\q40-windows.json` (falls back to legacy `C:\notensor-windows\q40-windows.json` if present).
That file is yours - it is this box's machine-specific layout, so the repo ships no example (the format is
`serve.server`'s config JSON: the `exe` you built, the model paths, `--vram-reserve-mib`, the sampling block; the
simplest honest start is a posture copied from a machine that has one, with its paths adapted). Without it the
launcher exits with the missing-config error.

Then:

`run-q40.ps1 -Port 8080` (256K context, DFlash2, tuned rocBLAS, vision + video) or `run-q40-1m.ps1` (1 M context,
KV streaming). Build `strata-vision-hip` too if you want pictures and video - the serve loads the vision tower for
them. Then:

```powershell
# from a dev checkout (NOT shipped in this release tree), pointed at the serve:
python terminal\tools\perf\vision_video_smoke.py --port 8080 --out "$env:USERPROFILE\.notensor\logs\vision.json"
python terminal\tools\perf\longctx_probe.py --port 8080 --mode fresh --ctx 2000,8000,48000 --tokens 64
```

Those two are the usage gates on a running serve - **they are dev-tree tools** (with the image gate,
`terminal/tools/image/gate` / `docs/IMAGES.md`, and the records under `docs/dev-log/`): this release tree
does not ship them, so run them from a dev checkout pointed at the serve, or read them as the definition of
what "works" means. The Windows pass of 12.12. was the first time the fork's picture reader ran on a real
Windows-AMD card; both gates must print PASS after any change to the vision path.

## 5. Tune rocBLAS per stack

The table loader refuses a table whose rocBLAS version differs from the running library (by design: solution indices
are build-specific). After any ROCm/TheRock change:

```powershell
cmake --build terminal\flash_next_windows_build --target tune_rocblas_v2
.\terminal\flash_next_windows_build\tune_rocblas_v2.exe --geometry q4_lite --tuning-out therock\tables\<lib_sha16>\gfx1030-rocblas-<rocblas version>-windows-q4lite.txt
```
(Or use the live **V2 rocBLAS Tuner** card inside `notstrata-ui` → **Tools**, which streams rows unbuffered with ETA and progress.)

The serve log must say `rocBLAS tuning enabled (… rows …)`; a refused table is a log line, not an error. The pinned TheRock **`5.10.0.cd3e9b12c61-dirty`** tables ship in `terminal/tools/hip/` (`gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows.txt`, `-windows-q4lite.txt`, `-glimmer.txt`, `-nemochonk.txt`, `-q4lite.txt`, and `gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty.txt`). Rebuilding or updating TheRock can move the version string or `lib=` SHA-256 prefix - re-tune with `tune_rocblas_v2.exe` after an upgrade.

## 6. What is not done

- The Terminal's POSIX owner runtime (`strata runtime`, `fcntl.flock` leases): the dev tree's
  `minimal_server_smoke.py` ends with "this owned-runtime check currently requires POSIX"; the serve suite on
  Windows: 2,489 tests, 38 failures, 6 errors. The engine and the HTTP server are unaffected.
- **Prebuilt release packaging added (`package-artifacts.ps1` / `install-prebuilt.ps1` / `setup.cmd -PrebuiltZip`).** Deduplicated zip ships all 7 Windows binaries, 5 V2 `rocBLAS` tables, and a single shared `terminal\therock-runtime\` with SHA-256 verification and NTFS hardlink DLL staging.
- No pack build on Windows: the q40 pack (and the IQ3_XXS / IQ4_XS flavors) is still made by the Linux setup and
  copied across (§4). A community fork built one from a raw GGUF on Windows in Python
  (`Kickskii/Strata-gfx1031-fork`, 13.12.2026) - the portable chain is there; the official path is not written.
- **All 5 Windows profiles (7 binaries) are binary-verified on RX 6800 (`gfx1030`, 24.12.2026).** `setup.cmd` now
  runs native Windows CPU/RAM/VRAM/rocBLAS probes, checks `SeLockMemoryPrivilege`, verifies LF-pinned TheRock patches,
  and auto-generates hardware-adaptive `*-windows.json` configs for all 5 model families (skipping broken Linux symlinks).
  `STRATA_NEMOCHONK_RDNA2_HHS=1` (legacy `NCX_RDNA2_HHS`) NemoChonk 32-row table loading, `q38` NVMe live serve (`READY 52.9 s`, `684.4 / 895.8 tok/s` PP at `3.1K / 12.4K`, `36.1–37.4 tok/s` dec), NemoChonk GSQ-RCO GGUF 10-codec CPU+GPU parity (20/20 PASS), and `vision_video_smoke.py` (4/4 image + video PASS) are live-verified.
- gfx1035 (Ryzen 680M, 660M - Rembrandt APUs) is accepted as experimental since 23.12. (`therock --check-build`,
  the launcher's UMA rules); no Windows build has run on one.
- Only gfx1030 tested. The first outside report is a gfx1031 card (RX 6800M: 101 tok/s decode, ~1100 prefill on
  IQ3_XXS, a community build that merges this repo's patches) - see the RDNA 2 note in §2; the official build's
  two routes for other cards are unverified.
- No Windows CI run yet: `.github/workflows/strata-port-ci.yml` has the linux-build / windows-build / windows-gpu
  (self-hosted, manual) jobs, YAML-valid, never executed. (The CI assumes the work-dir layout of §2 - a fresh
  clone needs the files placed as it expects.)

## 7. The Linux <-> Windows developer interface

`docs/DEV-ENVIRONMENT.md` (dev tree): two native checkouts, one bare repository on a shared disk as the hub, data by
configuration, never symlinks across the OS boundary.
