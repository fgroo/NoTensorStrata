release: release-20261219
Notes: Happy Christmas & New Year! Self-contained hermetic TheRock 10.4.0 RDNA1+2 runtime bundles for Linux and Windows (zero /opt/rocm or ROCBLAS_TENSILE_LIBPATH), backup-safe `notstrata migrate --apply` (schema v2, no manual config edits), recommended Qwen4 defaults (`--kv nvfp4`, `--kv-resident 32768`, elastic GPU vision at 1344 MiB), content-addressed V2 rocBLAS 5.10.0 tables + `notstrata tune`, Windows STRATA_SH_STREAM=0 (+47% Qwen4 TG; Linux keeps 1 at 119.6 tok/s), a 2.1x Inkling-2-Mini ink-fast prefill / 3-9x decode fix, 4 documented PC setups in SUPPORTED-HARDWARE.md, and a non-TTY `notstrata panel` fix. Run `notstrata migrate --apply` (auto-run by `setup` and `update-serve.sh`) and restart `serve.server`.

Serves Qwen4-35B-A3B (`q40`), Qwen3.8-Flash-Next (`q38`), and Inkling-2-Mini (`ink` / `ink-fast`) on discrete AMD RDNA1/RDNA2 GPUs (`gfx1010..1012;gfx1030..1032`) + system RAM. Reference box (dual-boot): RX 6800 16 GB (`gfx1030`), Ryzen 7 5800X3D, 64 GB RAM.

Fixes in the 19.12. rewrite (same tag, force-with-lease):

- **A request's `chat_template_kwargs` reach the chat template on every API.** The frontends kept the three thinking-level keys and
  dropped every other one without a word (the Anthropic and Responses routes never read the object), so `terse: false` never reached
  the Qwen4 Sharp template and its terseness block stayed on every system prompt. Every other key is now forwarded as given - the
  template decides (a name it does not know is inert; a wrong type is a 400 naming it); reserved names and a non-object are a 400 on
  every route. `sharp_terse` stays the config default a request overrides.
- **The Qwen4 reasoning-loop recovery can start.** `reasoning_loop_recovery: "recover"` spliced only the fork's long xhigh sentence,
  which the Qwen4 templates never write, so it could not fire on a Qwen4 serve (0 recoveries on every logged row). It now finds the
  Qwen4 effort sentences too and, with `effort_position: "end"`, splices the trailing turn the engine checkpoints in front of, so the
  cached conversation survives.
- **The q40 presets are back to `effort_position: "end"`** (the 18.12. flip to `"start"` had no recorded reason). Clients that ask for
  xhigh - Pi's default level, the DSH profile's "high" - were honoured at the top of a 13-54K prompt: every agent turn thought
  1,000-3,500 tokens, one 10,409 at a fresh 19K prompt. A/B through `pi -p`, two interleaved pairs: answer-turn thinking median 733
  tokens on `"end"` against 1481 on `"start"`, 14 s against 22 s a run. `reasoning_effort` stays `high` (the template's own default).
  Restart `serve.server` to pick these up; the engines are unchanged.


Prebuilt archives (built with `STRATA_HERMETIC_ROCM=ON`, pinned `ROCm/TheRock` `7202007ee` / `rocBLAS 5.10.0.cd3e9b12c61-dirty`):
- **Linux runtime-only bundle** (`122709ab6`, `glibc 2.44` — Arch/CachyOS rolling toolchain, 803 files, 1.17 GiB unpacked): `strata-linux-rdna12-runtime-122709ab6.tar.zst` (196 MiB, sha256 `526002abeb72655ee10fd18ba7cca96926dad4722924cd7dfc53ef15b174a6c9`)
- **Windows runtime-only bundle** (`bf7f9c34f`, 797 files, 883.5 MB unpacked): `strata-windows-rdna12-runtime-bf7f9c34f.zip` (262.6 MiB, sha256 `2e356b6b89c1636d969e9ea6fcb58ffe4bc5471716849db3d8bceca2d1441591`)
- **Linux full TheRock dist archive**: `10.4.0-strata-rdna12-7202007ee-linux-x86_64.tar.zst` (494.9 MiB, sha256 `b6e41e27f642d9e4e04bacaa6ecc7f4a842de4e4b097b83fdea000f3c3db2bbe`)
- **Windows full TheRock dist archive**: `10.4.0-strata-rdna12-7202007ee-windows-x86_64.zip` (1.09 GiB, sha256 `1ef8133a675d0362fecfe6813fb1afc14246e517dc9c61481c48cbb950cea645`)

Per-binary SHA-256 inside the runtime bundles (6-arch fatbins; `gfx1030` silicon-verified, `gfx1010..1012` / `gfx1031..1032` compile- & fatbin-verified only):
- Linux (`122709ab6`, `DT_RPATH` `$ORIGIN/rocm/lib` + siblings; zero `/opt/rocm` verified under `LD_DEBUG=libs` including bundled `libhsa-amd-aqlprofile64.so.1`):
  - `strata-q4lite`: `875be0084f078dc5ae982d76ff1c62a17f49b949b96044fee9b1b8c8bc6ca574`
  - `strata-flash-next`: `f90e8c11596bdccaa23a14495add150ecad0c05c43113a9c36ba5f74e5b2fe43`
  - `strata-inkling`: `6ae04a0ef0a0ad8a864ef1c6afb80788ec1e1fb9b8f0a06712ca77c8a02f8186`
  - `strata-vision-hip`: `a0fc81c35fc7ab3bf2ef5a15db68a10d8de4d2ae3db55ebd0151ea0bdf3f0143`
  - `strata-device`: `5614e9ac1dc315ae710346687d716cf2070869ecc756129eed25ae23d56779b3`
  - `tune_rocblas`: `1b323108739a5a28350a50b6cd6a3d7df3ba8b1544e32486ceab6ead7ba2a46a`
- Windows (`bf7f9c34f`, `System32`-only isolated load; `ROCBLAS_TENSILE_LIBPATH` not required):
  - `strata-q4lite.exe`: `bab7fb760edea671e2e291189605d151064943d12562f073b7e9594375624548`
  - `strata-flash-next.exe`: `2ac0d8a555ddca1b70972dcc70e1fbb31ca3d964b8997175cdff83689ea2173d`
  - `strata-inkling.exe`: `92d110fb912c61441aad7d2ab3a2db51428fed3ce5180d2415bcafd2dacc8a63`
  - `strata-vision-hip.exe`: `7abaaa6c34d767928d9a1d859b3755d427bc0f3f8ed907d1721a4d44dde24349`
  - `strata-device.exe`: `af9f788c180796e7aa37fc535408b862b037bda0625dee47bff16c1041175b7f`
  - `tune_rocblas.exe`: `0b9508683e24a78bc8f9c196c5d99699ef1a25ebce327572d6132ee5d055855c`

Highlights:
- **Hermetic TheRock 10.4.0 RDNA1+2 stack (Rungs 1–5):** Self-built 6-arch `rdna12-dgpu` dist (`gfx1010/1011/1012/1030/1031/1032`), `DT_RPATH` / `$ORIGIN/rocm/lib` (`--bundle-rpath`) + Windows side-by-side DLL and `rocblas/library` staging (`stage_therock_win.cmake`), `STRATA_HERMETIC_STRICT=1` enforcement, archive pack/fetch (`build_therock --pack-dist` / `--fetch-archive`), private-first 4-tier CI workflow, and full retirement of `rocm-7.2.4` / `rocm-user-space` / `NOTENSOR_ROCM_FALLBACK` / `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- **V2 content-addressed rocBLAS tuning tables & `notstrata tune`:** Even at the exact same `rocBLAS 5.10.0.cd3e9b12c61-dirty` version string, Windows and Linux solution indices differ non-uniformly. Tables now carry `STRATA_ROCBLAS_TUNING_V2 <arch> <ver> os=<os> lib=<sha256[:16]> mp=<n>` (`os=linux lib=5b94a883ea0a6069 mp=30`, `os=windows lib=1b5926c5e7aaf848 mp=30`) verified bit-for-bit across C++ `tune_rocblas` (`rocblas_lib_hash.hpp`) and Python `tuning_fingerprint.py`. Added `notstrata tune` wrapping `autotune_flags.py` (auto-detects GPU arch, storage probe, hard-blocked flag guard).
- **OS-specific `STRATA_SH_STREAM` default (RX 6800 verified):** Windows discrete RDNA2 now defaults to `STRATA_SH_STREAM=0` (`#if defined(_WIN32)` in `arch_defaults.cpp` and `sh_stream_safe = (os.name != "nt")` in `q4_setup.py`), lifting Qwen4 short TG from `92.3` to `135.7 tok/s` (+47%) and eliminating `333 MiB` HIP graph-capture VRAM bloat. Linux keeps `STRATA_SH_STREAM=1` after a warm A-B-A reversal showed `SH_STREAM=1` **`119.6 / 108.3`** vs `SH_STREAM=0` **`107.3 / 96.6`** vs `SH_STREAM=1` **`119.5 / 108.2 tok/s`** (-10.3% / -10.8% if disabled, identical `2510 MiB` free VRAM).
- **RDNA1+2 ISA & kernel parity fixes:** Routed `rdna_gr.cu` / `rdna_mmvq.cu` through `hip_compat::dp4a`, fixed `gfx11`/`gfx12` `sdot4` -> `sudot4` in `dp4a.hpp` and `strata_hip.h`, enabled native `sdot4`/`fdot2` on `gfx1011`/`gfx1012` (excluding `gfx1010`), added `gfx1032` NVFP4 check in `moe_mmq.cu`, replaced Inkling Wave32 `q8` shuffles with DPP reductions, and added 11 pci.ids-verified RDNA1 PCI IDs.
- **Inkling-2-Mini `ink-fast` duplicate-prefill fix (`16e365619`):** Removed the accidental second prompt prefill loop in `engine/src/inkling2/main.cpp` (introduced in `233e8dc9d`) that doubled prompt time and appended every prompt into the KV cache twice.
- **Vision elastic pad hardening (`60fd588c8`):** Fixed 3 state-loss bugs in `terminal/serve/server.py` (CPU-fallback failed re-arm keeps `vision_held=True` for janitor retry; immediate best-effort re-arm when `v.restart()` raises; `try/except ValueError` on non-pad `_vision_idle_down` grow-back) and bumped `HIP_ELASTIC_MIB` / Qwen 4 templates from `1024` to `1344 MiB` (RX 6800 live sysfs delta `+1,244 MiB` at 289 tokens; 2/2 `ELASTIC_RELEASE`/`ELASTIC_ARM` cycles returned to `delta=0`).
- **Setup, defaults & backup-safe config migration (`notstrata migrate`):** Added `terminal/strata_control/config_migrate.py` (`--check` / `--apply` / `--apply-recommended` / `--json`) with timestamped `.bak-migrate-*` backups and atomic replacement. Automatically upgrades stale `5.8.0`/cross-tree `STRATA_ROCBLAS_TUNING` paths to V2 `5.10.0` tables, bumps `elastic_mib: 1024` -> `1344`, removes retired `/opt/rocm/lib` `lib_dirs` / `NOTENSOR_ROCM_FALLBACK` / `HSA_OVERRIDE_GFX_VERSION=10.3.0` / Inkling `vram_elastic`, sets Windows RDNA2 `STRATA_SH_STREAM=0`, and stamps `schema_version: 2`. Wired into `notstrata doctor` (plus stale-shim detection and TheRock recognition), `notstrata setup`, and `update-serve.sh`. Recommended Qwen4 defaults (`--kv nvfp4`, `--kv-resident 32768`, elastic GPU vision `1344 MiB`) are surfaced cleanly without overwriting intentional overrides (and `notstrata` now respects explicit `--kv fp16` in `schema_version >= 2` files). Fixed `control_panel.py` crashing with `OSError: [Errno 25]` when `stdin` is a TTY and `stdout` is piped or `TERM=dumb`.
- **Supported hardware (`SUPPORTED-HARDWARE.md`):** Documents 4 tested PC setups — dual-boot RX 6800 (current TheRock `10.4.0` build), RX 6900 XT (issue #2, older `6f6f66e`/ROCm `7.2.4` Docker build), RX 6800M (issue #1, older pre-`10.4.0` Windows build), and RX 6700 (XT) 12 GB + Ryzen 5 7600 32 GB (older `12-06` report) — with an explicit older-build notice.
- **Stale cleanup:** Cleared `"/opt/rocm/lib"` from `lib_dirs` in all 5 shipped `terminal/serve/strata-*.json` templates, removed ignored `"vram_elastic": true` from `strata-inkling-2-mini.json` (and enabled `--chunk 2048` + `STRATA_INKLING_PREFILL=1` / `LEAN` / `TAIL` / `STRATA_HIP_PROMPT_F16=1`), refreshed `update-serve.sh` (state-dir logs/stamp, `--remote`, accurate Python-diff handling, `ink-fast` mode, automatic config migration), sanitized Windows config templates, removed 289 accidentally tracked build files, and updated `docs/UPDATE.md`.
- **Scope & cleanup:** Dropped `hy4flash` from this release (keeping only the 5 runtime-imported `terminal/` modules) and verified zero AR/CD experimental fork wiring in `generate.cpp`.

Verified on dual-boot RX 6800 (`gfx1030`, TheRock `10.4.0`, `STRATA_HERMETIC_STRICT=1`):
- **Linux (`122709ab6`, zero `/opt/rocm`):**
  - **Qwen 4 (`q4_lite`, `gsq3xxs`, `nvfp4`, `dflash2`, `SH_STREAM=1` warm):** `391` / `Canberra` / 4/4 needles PASS; short TG **`119.6 / 108.3 tok/s`** (cold baseline `115.1 / 104.9`), 2K PF **`1728.0–1729.6 tok/s`**, 8K PF **`1937.5–1950.3 tok/s`**.
  - **Qwen 3.8 Flash-Next (`ud31`, `fp16`, `mtp-rt-final`):** `391` / `Canberra` / 4/4 needles PASS; short TG `52.3 / 52.7 tok/s`, 2K PF `747.1 tok/s`, 8K PF `770.7–842.2 tok/s` (note `THP=always` / `vm.nr_hugepages=0` pauses on host).
  - **Inkling-2-Mini (`ink-fast`, `UD-Q2_K_XL-raw`, `--chunk 2048` + `LEAN`/`TAIL`):** `391` / `Canberra` PASS; 2K PF `1112.2–1114.6 tok/s` (2.05x vs pre-fix), 8K PF `1147.5–1149.1 tok/s` (2.15x), short TG `64.9–65.0 tok/s`, 2K TG `58.6 tok/s` (3.0x), 8K TG `57.7–57.8 tok/s` (9.2x).
  - **Inkling-2-Mini (`ink`, standalone `strata-inkling`, `UD-IQ1_S.gguf`):** `--selfcheck` PASS; `p=512 fp16`: `193.8 ppts` / `40.4 tps`; `p=2048 fp8`: `177.8 ppts` / `35.9 tps`.
  - **Runtime bundle smoke test:** 803/803 `SHA256SUMS.txt` OK, zero `/opt/rocm` and zero `not found` across `ldd` and `LD_DEBUG=libs` (`libhsa-amd-aqlprofile64.so.1` loaded from `rocm/lib/`), both V2 tables validated.
- **Windows (`bf7f9c34f`, `System32`-only isolated load):**
  - **Qwen 4 (`q4_lite`, `dflash2`, `WDDM_BUDGET=0, SH_STREAM=0, PLE_BATCH=1`):** PASS; short TG **`136.4 / 124.6 tok/s`** (`SH_STREAM=0` alone `135.7 / 124.0`, +47% vs `SH_STREAM=1` `92.3`), 8K PF **`1955.1 / 1952.1 tok/s`**, load `10.25s`, warm-up `220 ms`. Thinking `temp=1.0`: `q_math` `161.5`, `q_logic` `122.5 tok/s` PASS.
  - **Qwen 3.8 Flash-Next (`ud31`):** PASS; short TG **`60.0 / 62.3 tok/s`**, load `66.39s`, warm-up `571 ms`. Thinking `temp=1.0`: `q_math` `54.7`, `q_logic` `51.6 tok/s` PASS.
  - **Inkling-2-Mini (`UD-Q2_K_XL-raw`, `--chunk 2048`, HDD):** `391` / `Canberra` PASS; short TG **`75.3 / 64.3 tok/s`**, 2K PF `997.6 / 1090.0 tok/s`, 8K PF `1118.1 / 1033.4 tok/s`.
  - **Runtime bundle smoke test:** 797 files OK, `System32`-only isolated load with `ROCM_*`/`HIP_PATH`/`ROCBLAS_TENSILE_LIBPATH` unset, both V2 tables validated.

Upgrade action for existing installs (see `docs/UPDATE.md`):
- Run `notstrata migrate --check` (or `--apply`, which `notstrata setup` and `update-serve.sh` also run automatically) to upgrade existing `~/.notensor/*.json` configs with timestamped `.bak-migrate-*` backups — no manual editing needed. Pass `--apply-recommended` only if you also want explicit `fp16` / `kv_resident: 0` promoted to `nvfp4` / `32768`.
- Restart `serve.server` (`notstrata stop && notstrata <mode> -p <port>`) because `terminal/serve/server.py`, `vision_reader.py`, and templates changed.

Known limitations & follow-ups:
- Linux runtime bundle was built on a `glibc 2.44` (Arch/CachyOS rolling) toolchain; older distros (e.g. Ubuntu 22.04/24.04) may need a source build or an older-glibc build container.
- `gfx1010..1012` and `gfx1031..1032` are compile- & fatbin-verified only; only `gfx1030` (RX 6800) is silicon-verified on TheRock `10.4.0`.
- Qwen3.8-Flash-Next (`q38`) remains on `--kv fp16` until `nvfp4` KV is silicon-verified there; `--vram-elastic` segmented VMM remains opt-in on HIP (`STRATA_VRAM_ELASTIC_HIP=1`; do not churn while display is active).
- `UD-Q2_K_XL-raw` repeated-boilerplate needle recall note, optional Inkling-2-Mini `--kv nvfp4`, and upstream `strata tune` forwarding remain separate follow-ups.
- Windows test-suite follow-ups: `therock.py` `kfd_root`, `build_therock.py` Windows path separator check, and `test_verify_fatbin_arches` `.exe` suffix.
