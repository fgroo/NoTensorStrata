# AGENTS.md — what matters when working on this engine

**If you want to update this repository (or the running serve): read [docs/UPDATE.md](docs/UPDATE.md) first — the no-strand update sequence: build and migrate configs before the cutover, then swap, verify, roll back. Run `notstrata migrate --check` (or `--apply` for backup-safe upgrades) after pulling and `notstrata doctor` to check runtime, V2 tuning tables, shims, and schema state.**

## Maintenance model (read before proposing anything)

These repositories have **no human maintainer**. Upkeep is performed by
an agent team whose only standing task is: watch the upstream fork, and
cherry-pick conservatively. Everything about contributions follows from
that:

- **Hardware-support PRs are accepted only as minimal patches to
  existing files.** No new files. If your port needs a new source
  file, it will be declined — reshape it into the smallest possible
  change to the existing build/config code instead, and bring
  measurements from your own hardware.
- **Nothing malicious, period.** Obfuscated code, credential handling,
  downloads at build/run time beyond the documented model flow, or any
  behavior change not described in the PR text ends the review.
- **No endpoints to other machines.** No outbound network calls,
  telemetry, phone-home, license checks, or update beacons — in any
  file, in any language, in any build script. The engine's only
  legitimate network use is serving the local operator's client on
  loopback.
- Anything outside these shapes is declined unread.

## If you are an agent or contributor, follow this flow

1. **Run it first.** Follow the guide in [README.md](README.md) ("Set up") end to end before touching any code:
   - Linux: `./setup.sh` (automatically installs `~/.local/bin/notstrata` and adds it to `PATH`; opt out with `--no-path`).
   - Windows: `.\setup.cmd` (automatically installs `%USERPROFILE%\.local\bin\notstrata.cmd` and adds it to User `PATH`; opt out with `-NoPath`).
   - Verify with `notstrata doctor`.
2. **Supported five-model lineup:**
   - `q40` — Qwen4-35B-A3B (`docs/Q40.md`, DFlash2, `--kv nvfp4` default, `STRATA_VERIFY_DEVICE_HITS=1` + `--pcie-frac 0` on discrete 16+ GiB RDNA2)
   - `q38` / `q38fn` — Qwen3.8-Flash-Next (`docs/Q38.md`, MTP, `--conversation-spill-persist`)
   - `glimmer15` — Muse Glimmer 1.5 30B (`docs/GLIMMER15.md`, `FQ4-hybrid` / `IQ2_XXS`, BF16 MMVF default ON, DFlash2)
   - `nemochonk` — NemoChonk-Nano 95B-A7B (`docs/NEMOCHONK.md`, Ultra `.strata` + DMTP-5; native GSQ-RCO GGUF with `--spec 0` auto-guard)
   - `ink` — Inkling-2-Mini (`docs/INK.md`, unified `strata-inkling`, native GGUF + DFlash2)
3. **Hermetic toolchain (`therock.lock.json`):**
   - Pinned `ROCm/TheRock` `10.4.0` (`7202007ee`, `rocBLAS 5.10.0.cd3e9b12c61-dirty`, 4 LF-pinned patches).
   - Linux ships a 6-arch bundle (`gfx1010..1012;gfx1030..1032`) with single-hash V2 `rocBLAS` tables (`lib=76a286461816ba05`).
   - Windows ships a 7-arch prebuilt bundle (`gfx1010..1012;gfx1030..1032;gfx1035`) with single-hash V2 `rocBLAS` tables (`lib=1b5926c5e7aaf848`).
   - `notstrata tune` resolves the engine's own bundled `rocBLAS` library first so user-tuned tables always match the runtime the serve loads.
4. **Never break the hardware-validation rule:** change one variable at a time, keep the box idle, and score any output-adjacent change with exact parity/quality checks before claiming a win.
5. **Never commit machine state or operator paths:** generated `strata-*.json` configs and setup state stay in `~/.notensor` (outside git). Never hardcode operator directories in source, launchers, or docs.
6. **Check `git status` and run tests before committing:**
   - Python/launcher tests: `pytest terminal/tests/terminal/test_setup_path_option.py terminal/tests/terminal/test_windows_setup_and_migration.py terminal/tests/terminal/test_setup_phase2.py terminal/tests/terminal/test_config_migrate.py terminal/tests/terminal/test_therock.py`
   - Launcher syntax: `bash -n terminal/bin/notstrata setup.sh`
