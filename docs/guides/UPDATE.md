# Updating NoTensorStrata (agent guide)

For an AI agent **currently serving a model** that wants the latest build.  The port never goes dark:
the agent's harness connects to `serve.server`, and the update swaps only the ENGINE CHILD — the server
detects it and respawns the engine from the new binary; requests that arrive during the ~7 s respawn
wait and complete.

**Supported modes & default ports:**

| Mode | Presets | Default port | Build command |
| --- | --- | --- | --- |
| Qwen 4 | `q40`, `q40-512k`, `q40-1m` (also `k`/`K`, `m`/`M`) | **23420** | `build-all` (`build-qwen4` + `build-vision`) |
| Qwen 3.8 Flash-Next | `q38`, `q38fn` | **23420** | `build-all` (`build` + `build-vision`) |
| Inkling 2 Mini | `ink`, `ink-fast` | **23420** | `build-all` (`build`) |
| Muse Glimmer 1.5 | `glimmer15`, `glimmer15-128k` | **23430** | `build-glimmer` |
| NemoChonk | `nemochonk`, `nemochonk-512k`, `nemochonk-1m` | **23440** | `build-nemochonk` |

`--mode` is required; `--port` defaults automatically to the family port above before any health check runs.
Pass `--remote <name>` if you fetch from a remote other than `origin`, and `--extra "..."` / `--foreground`
for backwards compatibility (an engine-only swap preserves the running `serve.server`'s existing flags, and
`update-serve.sh` always runs in the foreground).

## Upgrading from the previous release (cold upgrade recommended)

This release introduces hermetic `therock/current` (`shell5-v3-pkg` on Linux; Windows pending),
`schema: 2` configs under `NOTENSOR_STATE_DIR` (`~/.notensor`), unified `strata-inkling2mini`,
and the new launcher UIs (`notstrata-ui` on Linux, `NoTensorStrataLauncher.exe` on Windows).
Do **not** rely on an engine-only hot-swap across this transition; instead:

```sh
notstrata stop
git pull --ff-only
notstrata migrate --check && notstrata migrate --apply   # creates .bak-migrate-* backups
./setup.sh --check                                       # verify hermetic therock/current
# rebuild/restage the 5 canonical strata-* engines, then:
notstrata <mode>                                         # or: terminal/bin/notstrata-ui
```

Do not broadcast `agent-update-alert` until Windows `shell5-v3` and `NoTensorStrataLauncher.exe` are verified.

## The update

```sh
# 0. CHECKPOINT YOURSELF: an in-flight reply is given up to 45 s to finish; a reply that is still
#    running when the engine swaps fails once (EngineDied) - finish or note your state first.
git fetch origin && git log --oneline HEAD..origin/main    # see what the update brings
./update-serve.sh --mode q40 --port 23420 --ref origin/main --dry-run   # READ the plan
./update-serve.sh --mode q40 --port 23420 --ref origin/main              # do it
# then PROVE you are not stale:
curl -s localhost:23420/health        # model, video_mode, loaded, update_status
notstrata doctor                      # ROCm, pack, PATH, setup state - all [ok]
```

## Safety guards (dirty trees, branch-safe rollback, smoke verification)

1. **Dirty working tree refusal:** before fetching or checking out, `update-serve.sh` refuses if
   `git status --porcelain` is non-empty. Commit/stash changes first, or pass `--allow-dirty` explicitly.
2. **Branch-safe rollback:** the script records `OLD_BRANCH=$(git symbolic-ref --quiet --short HEAD || true)`
   before checkout. On serve-layer Python refusal, TheRock failure, or build failure it checks back out to
   `$OLD_BRANCH` instead of leaving detached `HEAD` (falling back to `$OLD_SHA` only when already detached).
3. **Serve-layer Python check:** if the diff touches `terminal/serve/**/*.py`, the script refuses unless
   `--allow-serve-restart` is passed. That flag still swaps only the engine child — restart `serve.server`
   (`notstrata stop && notstrata <mode> -p <port>`) afterwards to load the new Python files.
4. **Strict post-swap smoke test:** after respawning the engine child, the script sends a 1-token chat
   completion with `X-Strata-No-Notice: 1` and verifies a non-empty JSON response with no `error`, non-empty
   `choices`, and non-blank `message.content`. If smoke fails, `update-serve.sh` exits non-zero, marks status
   `FAILED`, does **not** write `$STATE_DIR/update-serve-last-swap`, and does **not** print `UPDATED`.
5. **Cooldown:** swaps are refused for 630 s after the previous successful swap (matching the breaker window).

## Upgrading to hermetic TheRock & source rebuilds

- **No `rocm-7.2.4` fallback or `HSA_OVERRIDE_GFX_VERSION`:** Hermetic binaries carry `DT_RPATH`
  (`$ORIGIN/rocm/lib` with `--bundle-rpath`). Set `STRATA_HERMETIC_STRICT=1` to fail closed if anything
  resolves outside the pinned TheRock dist.
- **Prebuilt dist archive:** `python3 -m strata_control.build_therock --fetch-archive ...` pulls and
  SHA-256-verifies the pinned RDNA1+2 TheRock dist without installing distro `/opt/rocm` packages.
- **Change detection & source rebuild flags:** `update-serve.sh` checks diffs in `therock.lock.json`,
  `terminal/tools/hip/therock-patches/`, and `terminal/strata_control/therock_source_build.py`.
  - If they change and you do **not** pass `--rebuild-therock`, the script prints a clear notice explaining
    how to fetch the matching dist or trigger a source rebuild.
  - To rebuild from source inside `update-serve.sh`:
    ```sh
    ./update-serve.sh --mode q40 --port 23420 --ref origin/main \
      --rebuild-therock --therock-subproject rocBLAS \
      --therock-src /path/to/therock/src --therock-build /path/to/build \
      [--therock-stage /path/to/dist/rocm]
    ```
  - Pass `--skip-therock` to skip detection/rebuild explicitly.
  - When `--therock-src` is provided, the script verifies and idempotently applies the pinned **4-patch bundle**
    listed in `therock.lock.json` (`terminal/tools/hip/therock-patches/`):
    1. `01-therock-hipblaslt-client-flag.patch` (`.`) — disable hipBLASLt test client when `THEROCK_BUILD_TESTING=OFF`
    2. `02-rocm-libraries-amdisa-cstdint.patch` (`rocm-libraries`) — missing `<cstdint>` for GCC 15/16
    3. `03-rocm-systems-host-defines-noinline.patch` (`rocm-systems`) — guard `__noinline__` macro
    4. `04-amd-llvm-clang-codegenoptions-qualify.patch` (`compiler/amd-llvm`) — qualify `clang::CodeGenOptions` for MSVC/Windows
- **Architectures & hermetic builds:** `notstrata build`, `build-qwen4`/`build-q4`, `build-all`, and
  `build-vision` (`build_vision_hip`) all pass `hermetic_cmake_flags engine "$(therock_root)"` and honor
  `STRATA_HIP_ARCHS` (default `gfx1030`).

## Deep config migration & autotune archival

`update-serve.sh` and `notstrata setup` automatically run `python3 -m strata_control.config_migrate --apply`
(creating timestamped `.bak-migrate-*` backups before modifying any file; preview with `notstrata migrate --check`):

- Updates `STRATA_ROCBLAS_TUNING` from retired `5.8.0` / `5.10.0.cd3e9b12c61-dirty` paths to single-hash `therock/tables/<sha16>/`.
- Bumps `"elastic_mib": 1024` to `1344` in Qwen 4 configs (`strata-vision-hip` measured `+1,244 MiB` on RX 6800).
- Migrates stale Qwen 4 EXPDEC env defaults:
  - `STRATA_EXPDEC_MINB`: `"4"` → `"2"` (fixes Q4_K T=1 loss; bitwise identical on IQ mix).
  - `STRATA_EXPDEC_GSW_KQ`: missing or `"0"` → `"1"` when `STRATA_EXPDEC=1` (fuses K-quant gate/up).
- Removes obsolete `"lib_dirs": ["/opt/rocm/lib"]`, retired `NOTENSOR_ROCM_FALLBACK` / `HSA_OVERRIDE_GFX_VERSION=10.3.0`,
  and unused `"vram_elastic": true` from Inkling configs.
- On Windows discrete RDNA2, sets `STRATA_SH_STREAM=0` (+47% Qwen 4 TG, avoids 333 MiB graph bloat); Linux keeps `1`.
- **Non-destructive autotune archival:** when `therock.lock.json` or `terminal/tools/hip/` changes,
  `update-serve.sh` passes `--archive-stale-autotune --current-engine-sha <sha> --current-rocblas-hash <hash>`
  so mismatched `${STATE_DIR}/autotune/*.json` profiles move cleanly to `autotune/archive/` (never deleted,
  never overwritten). Pass `--tune` to run an opt-in post-swap `notstrata tune`.

## Live ASCII update-state streaming

While `update-serve.sh` runs, it atomically writes `${STATE_DIR}/update-status.json` via
`terminal/strata_control/update_status.py` across the pipeline:

`PULLING -> CONFIG -> THEROCK -> BUILDING -> TUNING -> WARMING_UP -> READY` (or `FAILED`)

- **Inspect from CLI:**
  ```sh
  PYTHONPATH=terminal python3 -m strata_control.update_status show --state-dir "${NOTENSOR_STATE_DIR:-$HOME/.notensor}" --ascii
  PYTHONPATH=terminal python3 -m strata_control.update_status show --state-dir "${NOTENSOR_STATE_DIR:-$HOME/.notensor}" --json
  ```
- **HTTP endpoints:** `/health` and `/metrics` both include `"update_status"` (`null` when idle/stale/expired).
- **Streaming notices:** while an update is active (or freshly `READY`/`FAILED` within the 120 s TTL),
  `serve.server` streams the pure-ASCII status banner inside its framed notice box on phase/subproject/detail
  changes (or every >= 15 s while active) without consuming the normal release-notice delivery budget.
  Stale PIDs are detected automatically (`os.kill(pid, 0)`) so a crashed updater never sticks a banner forever.
- **Per-request opt-out:** send header `X-Strata-No-Notice: 1` (or set `NOTENSOR_RELEASE_NOTICE=0` /
  create `~/.notensor/release-notice.opt-out`) to skip both release notices and live update banners.

Example rendered banner (`width=74`):

```text
NOTENSORSTRATA UPDATE  [BUILDING]  q40 :23420
[ok]PULL -> [ok]CFG -> [--]THEROCK -> >>[BUILD]<< -> [..]TUNE
-> [..]WARMUP -> [..]READY
[#############-------]  65%   elapsed 01m24s
now: building build-qwen4 build-vision (build-all)
rev: a1b2c3d -> e4f5a6b
notes: hermetic RDNA2 build + live ASCII update banner
```

## Windows legacy `C:\notensor-windows` cleanup (agent guide)

Windows configs, logs, `.venv`, `pack\`, learned profiles, launcher state, and temp staging now
default to **`NOTENSOR_STATE_DIR`** (`%USERPROFILE%\.notensor`, or `%USERPROFILE%\.notensor-dev`
for a dev checkout), matching Linux. Legacy `NOTENSOR_WIN` is still honored if explicitly set, and
`notstrata.ps1` / `setup.ps1` / `run-q40*.ps1` warn when falling back to `C:\notensor-windows`.

Safe migration and cleanup steps for an agent on Windows:

```powershell
# 1. Stop any running serve and inspect what lives in C:\notensor-windows
.\notstrata.cmd stop
Get-ChildItem C:\notensor-windows -Force

# 2. Target state dir (use .notensor-dev for a dev checkout)
$State = if ($env:NOTENSOR_STATE_DIR) { $env:NOTENSOR_STATE_DIR } else { Join-Path $HOME ".notensor" }
New-Item -ItemType Directory -Force -Path $State | Out-Null

# 3. Copy or regenerate configs / pack (do NOT delete if a repo checkout still lives inside C:\notensor-windows\notstratadev!)
.\notstrata.cmd emit-configs
if (Test-Path C:\notensor-windows\pack) { Move-Item C:\notensor-windows\pack "$State\pack" }

# 4. Recreate .venv under $State\.venv (or move it if you verify paths), then test startup
#    py -3.12 -m venv "$State\.venv"
#    & "$State\.venv\Scripts\python.exe" -m pip install -r terminal\requirements.txt
.\setup.cmd -Check
.\notstrata.cmd doctor

# 5. Only after confirming configs, logs, .venv, and NO git checkout remain in C:\notensor-windows:
#    Remove-Item -Recurse -Force C:\notensor-windows
```

> **Note:** Check `C:\notensor-windows\notstratadev` and `C:\notensor-windows\release-artifacts`
> before deleting the folder — move any repo checkout, benchmark outputs, or saved configs first.

## The facts

- The port never closes; the harness sockets are the same sockets as before the update.
- Requests that arrive during the ~7 s engine respawn WAIT server-side and complete.
- New configs (sampling, video) ride the configs in the tree; `/health` states the effective posture —
  check it after the update instead of assuming.
- New release changed a model file? `notstrata setup q40 --offline` verifies against the pins without
  the network (run it before the swap with `--skip-build`).
- Rollback: `git checkout <previous-tag>` and rerun the script (it swaps the engine back the same way).
- Automatic updates via `serve.server._schedule_automatic_update` default to `NOTENSOR_UPDATE_REF` or `origin/main`.
- **The banner's width tell (`NOTICE_FRAME_NARROW`):** read at frame time from env or `~/.notensor/notice-frame-narrow`
  for terminal emoji width tuning (live update status banners themselves are pure ASCII so they always align cleanly).
