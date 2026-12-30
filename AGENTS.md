# AGENTS.md — Working Guide for NoTensorStrata

If you are updating this repository or a running serve, read [docs/guides/UPDATE.md](docs/guides/UPDATE.md) first: build and migrate configs before cutover, swap cleanly, verify, and keep a rollback path (`notstrata migrate --check` / `--apply`, then `notstrata doctor`).

## Maintenance Model

This repository **has a human maintainer — who needs breaks**. Day-to-day maintenance and reviews happen alongside AI agent assistance, so optimize for changes that a tired human can read and verify quickly:

- **Small, focused, one-job changes.** Don't mix refactors, renames, and performance tweaks in one patch. Include measurements from your own hardware for kernel or tuning changes.
- **No malicious code or hidden network calls.** Obfuscated code, credential handling, telemetry, phone-home, license checks, update beacons, or undocumented downloads end the review. Serving only speaks to the local client on loopback (plus explicitly documented model downloads during setup).
- **Respect the boundaries.** Put new code in its owning layer below — never re-introduce forwarding shims or copy-pasted quant grids.
- **Hardware focus:** the maintainer mainly uses **Linux and `gfx1030`**. If you hit major issues on other hardware or OSes, please be kind and open an issue or PR on the repo with your fix and proof (exact repro, logs, parity/benchmark numbers).

## Repository Layout

The codebase is organized into clean, self-contained layers (zero forwarding shims):

- `models/<family>/` — per-family wiring (`model.json`, `tables/`, `tokenizer/`, `golden/`, `quants/` slot headers, and family-specific runtime/source for `qwen4`, `qwen38fn`, `glimmer15`, `nemochonk`, `inkling2mini`).
- `primitives/` — shared architecture blocks (`attn/`, `draft/`, `gemm/`, `moe/`).
- `quant/` — model-agnostic codecs (`quant/codecs/`) and Tier 0/1 kernels (`quant/kernels/{generic,common,arch/*}/`).
- `runtime/` — central flag registry (`flags.json`, `flag_aliases.json`), `defaults.json`, pure 5-layer `config_gen/`, `serve_config_schema.json`, and `ui_catalog.json`.
- `engine/` — C++20/HIP/CUDA build and shared core (`engine/src/program/` shared by `qwen4`/`qwen38fn`, `engine/src/qwen35moe/` for Qwen3.5/3.6/3.8 MoE, plus `glimmer15/`, `inkling2mini/`, `nemochonk/`).
- `terminal/` — `notstrata` CLI (`terminal/bin/notstrata`), `strata_control/`, `serve/` HTTP/stdio server and web UI, `strata_cli/`, and Windows launcher (`NoTensorStrataLauncher`).

## Canonical Naming & Flags

- **`q35`** for `qwen35moe` (not `qwen38fn` — `qwen38fn` and `qwen4` share `engine/src/program/`).
- **`inkling2mini`** for Inkling-2-Mini (legacy aliases `ink`, `ink-fast` stay supported; binary: `strata-inkling2mini`).
- **`nemochonk`** for NemoChonk (avoid `ncx` shorthand; legacy `NCX_*` env vars stay isolated in `runtime/flag_aliases.json`).
- **`notstrata ui`** opens the local web launcher (`webui` and `launcher` are synonyms); Windows GUI is `NoTensorStrataLauncher`.
- **One flag = one job, folder = prefix:** register env/CLI flags in `runtime/flags.json` using the owning folder prefix (`STRATA_<BLOCK>_*`, `STRATA_<FAMILY>_*`, `STRATA_QUANT_*`, or `STRATA_*`).

## Five-Model Lineup

- `q40` — Qwen4-35B-A3B ([docs/guides/Q40.md](docs/guides/Q40.md), DFlash2, `--kv nvfp4` default, `sdot4=256`)
- `q38` — Qwen3.8-Flash-Next ([docs/guides/Q38.md](docs/guides/Q38.md), `UD-IQ1_S` + `Q8_0` engram + MTP, `L3_LOOKAHEAD=0` default)
- `glimmer15` — Muse Glimmer 1.5 30B ([docs/guides/GLIMMER15.md](docs/guides/GLIMMER15.md), `FQ4-hybrid` / `IQ2_XXS`, BF16 MMVF ON, DFlash2)
- `nemochonk` — NemoChonk-Nano 95B-A7B ([docs/guides/NEMOCHONK.md](docs/guides/NEMOCHONK.md), `Ultra-trunk-MX` `.strata` + DMTP-5; native GSQ-RCO GGUF)
- `inkling2mini` — Inkling-2-Mini ([docs/guides/INK.md](docs/guides/INK.md), unified `strata-inkling2mini`, native GGUF + DFlash2)

## Contributor / Agent Workflow

1. **Run it first.** Follow [README.md](README.md) ("Set up") and verify with `notstrata doctor`:
   - Linux: `./setup.sh` (installs `~/.local/bin/notstrata`; opt out with `--no-path`).
   - Windows: `.\setup.cmd` (installs `%USERPROFILE%\.local\bin\notstrata.cmd`; opt out with `-NoPath`).
   - Web launcher: `notstrata ui`.
2. **Hermetic toolchain (`therock.lock.json`):**
   - Pinned `ROCm/TheRock` `10.4.0` (`7202007ee`, `rocBLAS 5.10.0.cd3e9b12c61-dirty`, patches `#01`–`#07` incl. `#05b`).
   - Targets consumer AMD RDNA1/2 (`gfx1010..1012;gfx1030..1032`) with single-hash content-addressed `rocBLAS` tuning tables (Linux `shell5-v3-pkg` `lib=4fa9e3aad700c2a0`, Windows `shell5-v3` `lib=b0762f57bc844fff` — 6 tables committed incl. `gfx1031` `q4lite`, `release-20261230` zip `34aed604` built at `030cce6dc`).
   - `notstrata tune` resolves the engine's bundled `rocBLAS` library first so tuned tables match what the serve actually loads.
3. **Hardware validation:** change one variable at a time, keep the GPU idle, and verify exact parity/quality checks before claiming a speedup.
4. **No machine state or operator paths:** generated configs and state live in `~/.notensor` (outside git). Never hardcode user directories, host IPs, or personal emails in code, launchers, or docs.
5. **Check before committing:**
   - Check `git status` and keep changes scoped.
   - Syntax: `bash -n terminal/bin/notstrata setup.sh` (and preserve CRLF on `*.bat`/`*.cmd`/`*.ps1`).
   - Python tests: `PYTHONPATH=terminal python3 -m pytest terminal/tests/terminal/test_setup_path_option.py terminal/tests/terminal/test_windows_setup_and_migration.py terminal/tests/terminal/test_config_migrate.py terminal/tests/terminal/test_therock.py`
