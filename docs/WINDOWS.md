# Windows (AMD HIP via TheRock) - build, run, tune, sync

Status: **working since 13.12.2026** on this project's reference card (RX 6800, gfx1030, Windows 11 26300, Adrenalin
32.0.21045): the engine builds, serves at Linux parity, 1 M context streams, vision and video run on the GPU. The
measurements live in the dev tree (`docs/dev-log/benches/windows/pass1-20261213/`, not part of this release tree).
The machinery: `terminal/tools/windows/`.

## 1. Why TheRock, not the HIP SDK

AMD's HIP SDK for Windows lists every RX 6000 card as unsupported (the 7.2 matrix: gfx1030 ❌ for runtime and SDK).
**TheRock** - ROCm's open build-and-release pipeline, the official release path since ROCm 7.14 - publishes nightly
wheels for Windows with gfx1030 *release-ready* in TheRock's current GPU matrix (the 7.14 branch page still left the
column blank; the `whl-next` nightlies this guide installs carry the current one). That is the whole trick: the fork's
sources stay ours, and the compiler, runtime and rocBLAS come from a current, maintained stack instead of a frozen SDK.
(The Linux side runs the same card on ROCm 7.2.4 packages; the fork's code is portable across both - the only
per-stack artifact is the
rocBLAS tuning table, see §5.)

## 2. Prerequisites

- Windows 11 22H2+, Adrenalin driver, Git for Windows, VS 2022 Build Tools (C++ workload), CMake >= 3.26, Ninja, Python 3.12.
- TheRock into a venv (no SDK installer):
  ```powershell
  py -3.12 -m venv C:\notensor-windows\.venv
  C:\notensor-windows\.venv\Scripts\Activate.ps1
  pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-gfx1030]"
  rocm-sdk test        # OK
  rocm-sdk targets     # lists gfx1030
  & "$(rocm-sdk path --bin)\hipInfo.exe"   # AMD Radeon RX 6800 / gfx1030
  ```
- **Other RDNA 2 cards** (gfx1031: the RX 6800M and the other Navi 22 parts; gfx1032: the RX 6600 family, incl. the
  6600M / 6650M / 6700S / 6800S notebook SKUs): this guide is written and tested on gfx1030 only. The engine's code
  objects are built for the target `rocm-sdk targets` lists, so either install the matching extra (`device-gfx1031`,
  `device-gfx1032`) and build for it, or keep the gfx1030 build and set `HSA_OVERRIDE_GFX_VERSION=10.3.0` for the
  serve process (the usual RDNA 2 cross-card switch). Neither route has been run on this project's hardware - a
  report is welcome. The shipped rocBLAS tuning table is per GPU and per rocBLAS build; rocBLAS refuses a table for
  another GPU and runs its defaults (safe, slower) - §5 says how to tune your own.
  **The verification is yours**: build for your card's own arch (or run the gfx1030 fallback), start the serve once,
  and read the startup lines - an empty `strata: HIP [FALLBACK]:` list means no workaround is active; any line names
  what is degraded. Reports back are how a card moves from unvalidated to community-validated (docs/AMD_HIP.md keeps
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
- **The automated Windows build**: `.\terminal\tools\windows\build-windows.ps1` dot-sources `build-env.ps1`, runs the pre-flight, and builds `strata` + `tune_rocblas` for the detected arch(es) - `STRATA_HIP_ARCHS=gfx1030;gfx1031;gfx1032` makes one binary for every discrete RDNA2 sibling.
  - `python -m strata_control.therock --check-build --arch <arch>` refuses unsupported GPUs; the same check runs inside `.\terminal\tools\windows\build-windows.ps1` and `terminal/tools/hip/therock_build.sh` before CMake.
- Large pages for the expert arena (once): run `.\terminal\tools\windows\enable-large-pages.ps1` (self-elevates via
  UAC and grants `SeLockMemoryPrivilege` via `secedit`, no `lanmanserver` dependency; supports `-DryRun`), or set it
  manually in `secpol.msc` → Local Policies → User Rights Assignment → *Lock pages in memory* → add the account that
  runs the serve, then sign out and back in (the grant is a user right, not an elevation; without it the engine's arena
  allocation fails - upstream Strata issue #1412 documents the exact error).
- ffmpeg on `PATH` for video: install it first (`winget install ffmpeg`); the launcher adds the winget links dir.
- Environment: `NOTENSOR_WIN` (work dir, default `C:\notensor-windows`), `NOTENSOR_MODELS` (the models archive;
  the shared NTFS disk is drive `G:` on the Windows box).
- The clone's place: anywhere - the launchers locate this repo from their own position. Only the machine
  things live under `NOTENSOR_WIN` (venv, logs, posture); the bench scripts take the models root from
  `NOTENSOR_MODELS`.

## 3. Build

`terminal/tools/windows/build-env.ps1` dot-sourced, then the `cmake` block in `terminal/tools/windows/README.md`.
Clang is both the host and the HIP compiler on Windows (`engine/cmake/hip_backend.cmake`); `STRATA_GEOMETRY=q4_lite`
is the Qwen4-35B-A3B shape (the default geometry refuses the gsq3xxs pack: `expert geometry is not whole blocks`).
Targets that build today: `strata` (q4_lite and flash_next), `strata-inkling`, `strata-inkling2`, `tune_rocblas`,
`strata-vision` (CPU) and `strata-vision-hip` (GPU, `tools/vision`).

## 4. Run

Two things the repo does not carry, on purpose - you provide them:

**The models.** The engine reads the model files (pack, trunk shards, engram table, drafter) in place; there is no
Windows downloader or pack builder yet. Today's path: run the setup once on the Linux side - it downloads and builds
the model folder (the flat layout: the pack, the quant shards, the drafter and the n-gram table directly under
`models/<model>/`) - and point the posture at a copy of that folder. A Windows-only from-zero flow (fetch the pinned
Hugging Face shards, build the packs) is installer work, see §6. Symlinked pack folders do not resolve on Windows
(`WinError 448`) - the posture must name real files.

**The posture.** `run-q40.ps1` reads its serve config from `-Config`, default `C:\notensor-windows\q40-windows.json`.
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
python terminal\tools\perf\vision_video_smoke.py --port 8080 --out C:\notensor-windows\logs\vision.json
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
cmake --build build-q4lite --target tune_rocblas
.\build-q4lite\tune_rocblas.exe --tuning-out terminal\tools\hip\gfx1030-rocblas-<rocm-sdk version>-q4lite.txt
```

The serve log must say `rocBLAS tuning enabled (… rows …)`; a refused table is a log line, not an error. The 12.12.
table for TheRock `5.10.0.bbbcf44c3` is in the tree (+26 % prefill on Windows). Nightly wheels move the version
string - re-tune after an upgrade.

## 6. What is not done

- The Terminal's POSIX owner runtime (`strata runtime`, `fcntl.flock` leases): the dev tree's
  `minimal_server_smoke.py` ends with "this owned-runtime check currently requires POSIX"; the serve suite on
  Windows: 2,489 tests, 38 failures, 6 errors. The engine and the HTTP server are unaffected.
- No installer / packaging for Windows (`install.ps1`, engine packages) - the kit's AI pass stopped at the engine.
- No pack build on Windows: the q40 pack (and the IQ3_XXS / IQ4_XS flavors) is still made by the Linux setup and
  copied across (§4). A community fork built one from a raw GGUF on Windows in Python
  (`Kickskii/Strata-gfx1031-fork`, 13.12.2026) - the portable chain is there; the official path is not written.
- Only gfx1030 tested. The first outside report is a gfx1031 card (RX 6800M: 101 tok/s decode, ~1100 prefill on
  IQ3_XXS, a community build that merges this repo's patches) - see the RDNA 2 note in §2; the official build's
  two routes for other cards are unverified.
- No Windows CI run yet: `.github/workflows/strata-port-ci.yml` has the linux-build / windows-build / windows-gpu
  (self-hosted, manual) jobs, YAML-valid, never executed. (The CI assumes the work-dir layout of §2 - a fresh
  clone needs the files placed as it expects.)

## 7. The Linux <-> Windows developer interface

`docs/DEV-ENVIRONMENT.md` (dev tree): two native checkouts, one bare repository on a shared disk as the hub, data by
configuration, never symlinks across the OS boundary.
