# Updating NoTensorStrata (agent guide)

For an AI agent **currently serving a model** that wants the latest build.  The port never goes dark:
the agent's harness connects to `serve.server`, and the update swaps only the ENGINE CHILD — the server
detects it and respawns the engine from the new binary; requests that arrive during the ~7 s respawn
wait and complete.

**You fill in four things:** `--mode` (what you serve: `q40`/`q38`/`q40-512k`/`q40-1m`/`ink`/`ink-fast`), `--port` (the port
you serve on — the default is **23420**, say which, always), `--ref` (the target: a release tag or
`origin/main`), `--extra` (any launcher flags you were already running, quoted; leave out if none).
Pass `--remote <name>` if you fetch from a remote other than `origin`.

## The update

```sh
# 0. CHECKPOINT YOURSELF: an in-flight reply is given up to 45 s to finish; a reply that is still
#    running when the engine swaps fails once (EngineDied) - finish or note your state first.
git fetch origin && git log --oneline HEAD..origin/main    # see what the update brings
./update-serve.sh --mode q40 --port 23420 --ref origin/main --dry-run   # READ the plan
./update-serve.sh --mode q40 --port 23420 --ref origin/main              # do it
# then PROVE you are not stale:
curl -s localhost:23420/health        # the model id + video_mode + loaded
notstrata doctor                      # ROCm, pack, PATH, setup state - all [ok]
```

## What the script does (in order)

fetch + checkout the target (the running serve keeps its in-memory code; nothing breaks) →
**the serve-layer check**: if the update changes `terminal/serve/**/*.py`, the script REFUSES without
`--allow-serve-restart` (note: `--allow-serve-restart` only bypasses the refusal and still swaps only
the engine child — run `notstrata stop && notstrata <mode> -p <port>` afterwards to load the new Python
files) → **build** (the serve keeps answering; on build failure the tree rolls back and your serve was
never touched; logs & swap stamp live under `${NOTENSOR_STATE_DIR:-~/.notensor}`) → **wait for idle**
(an in-flight reply finishes, up to 45 s) → **swap the engine child** → a 1-token smoke through the
respawn → report.

## Upgrading to hermetic TheRock (`10.4.0` / `DT_RPATH`)

- **No `rocm-7.2.4` fallback or `HSA_OVERRIDE_GFX_VERSION`:** The old `rocm-user-space` / `NOTENSOR_ROCM_FALLBACK`
  swap and `HSA_OVERRIDE_GFX_VERSION=10.3.0` workarounds are retired. Hermetic binaries carry `DT_RPATH`
  (`$ORIGIN/rocm/lib` with `--bundle-rpath`); set `STRATA_HERMETIC_STRICT=1` to fail closed if anything
  resolves outside the pinned TheRock dist.
- **Prebuilt dist archive:** `python3 -m strata_control.build_therock --fetch-archive ...` pulls and
  SHA-256-verifies the pinned RDNA1+2 TheRock dist without installing distro `/opt/rocm` packages.
- **Auto-migrate stale keys in existing `~/.notensor/*.json` configs** (templates are updated; run
  `notstrata migrate --check` to preview or `notstrata migrate --apply` to upgrade in place with a timestamped
  `.bak-migrate-*` backup — `update-serve.sh` and `notstrata setup` also run it automatically):
  - Updates `STRATA_ROCBLAS_TUNING` from retired `5.8.0` / cross-tree paths to V2 `5.10.0.cd3e9b12c61-dirty{,-windows}{,-q4lite}.txt`
    (or `terminal/tools/hip` auto-scan if versions differ).
  - Bumps `"elastic_mib": 1024` to `1344` in Qwen 4 configs (`strata-vision-hip` measured `+1,244 MiB` on RX 6800).
  - Removes obsolete `"lib_dirs": ["/opt/rocm/lib"]`, retired `NOTENSOR_ROCM_FALLBACK` / `HSA_OVERRIDE_GFX_VERSION=10.3.0`,
    and unused `"vram_elastic": true` from Inkling configs.
  - Defaults missing `vision` to `"gpu"`, missing `kv_format` to `"nvfp4"` (`"fp8"` on RDNA4), and missing
    `kv_resident` to `32768` (discrete GPUs, >32K context); explicit overrides stay untouched unless you pass
    `--apply-recommended`.
  - On Windows discrete RDNA2, sets `STRATA_SH_STREAM=0` (+47% Qwen4 TG, avoids 333 MiB graph bloat); Linux keeps `1`.
- **Restart `serve.server` after this upgrade:** Python files (`terminal/serve/server.py`, `vision_reader.py`)
  and JSON templates changed, so after swapping/rebuilding run `notstrata stop && notstrata <mode> -p <port>`.

## The facts

- The port never closes; the harness sockets are the same sockets as before the update.
- Requests that arrive during the ~7 s engine respawn WAIT server-side and complete.
- New configs (sampling, video) ride the configs in the tree; `/health` states the effective posture —
  check it after the update instead of assuming.
- New release changed a model file?  `notstrata setup q40 --offline` verifies against the pins without
  the network (it must run BEFORE the swap; run it in step "build"'s place with `--skip-build`).
- Rollback: `git checkout <previous-tag>` and rerun the script (it swaps the engine back the same way).

## The banner's width tell (NOTICE_FRAME_NARROW)

An emoji's cell width is the viewer font's, not the server's. The frame reads a tell - `NOTICE_FRAME_NARROW` in the
environment, else the state file `~/.notensor/notice-frame-narrow` - naming the characters your terminal draws one
cell narrow (one per line, or as a string); the token `EMOJI` covers every emoji character. It is read at frame time,
so it can be changed without a serve restart. Empty or absent: the standard widths stand.

## The agent-update-alert

The what's-new lives in the release commit message itself (its `Notes:` line) - git log is the
changelog, no extra file. Two triggers, one channel:

- **While the serve runs** (default-on, once an hour; `NOTENSOR_UPDATE_ALERT=0` stands it down,
  `NOTENSOR_UPDATE_ALERT_S` the gap): an `ls-remote` reads the upstream tip; a newer one is fetched
  quietly and the alert arms with that release commit's `Notes:` line - the new version's own
  what's-new, streamed to your harness like any notice, before you ever pull. A remote that is not
  this tree's update source stands down by itself (the commit-count guard).
- **The operator's file**: `~/.notensor/agent-update-alert` (or `NOTENSOR_UPDATE_ALERT_FILE`) - write
  it any time (`release: <tag>`, the text) and the serve picks it up within a second. The old
  `agent-patch-notes` name stays read for one release.

Skips: `~/.notensor/release-notice.opt-out`, `NOTENSOR_RELEASE_NOTICE=0`,
`X-Strata-No-Notice: 1`. The stamp is per key: a delivered alert never re-delivers. Cut-time rule:
the release commit's `Notes:` line is the notice - write it well and the alert carries it.
