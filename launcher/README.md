# `notstrata` Portable Launcher (Prototype)

Standalone, **zero-dependency** (`std` only) Rust launcher for NoTensorStrata.
Builds offline in under 1 second on both Linux and Windows, with **no Python, no PowerShell, no `PATH` edits, and no C ABI**.

It simply manages the existing `engines/strata-*` binaries as subprocesses inside one portable folder:

```text
NoTensorStrata/
  notstrata          # (notstrata.exe on Windows)
  config.json        # one file, relative paths only
  engines/           # strata-qwen4(.exe), strata-nemochonk(.exe), ...
  rocm/              # hermetic TheRock runtime beside the engines
  models/            # default local model store (or set models_dir in config.json)
  logs/              # per-PID logs + notstrata.pid
```

## Build & Test (2 commands)

```bash
cargo test
cargo build --release
```

On Linux, point `CARGO_TARGET_DIR` at a scratch dir (e.g. `CARGO_TARGET_DIR=~/notstrata-launcher-target`)
to keep build outputs off slow disks. For Windows cross-build checks without booting Windows, run
`cargo xwin build --release --target x86_64-pc-windows-msvc` or use `ci-launcher.yml`.

## Commands

- `notstrata init` — write a default `config.json` next to the binary (if missing)
- `notstrata sensors` — live sysfs/procfs/rocm + recent `requests-engine-*.jsonl` telemetry as JSON
- `notstrata doctor` — check portable folder layout, `rocm/`, `engines/`, `models/`, policy rules, and VRAM
- `notstrata models` — scan `models_dir` for `.gguf`, `.rad`, `.strata`, and companion engram files
- `notstrata start [family|model]` — family modes `q40[-512k|-1m]` (alias `q40mid`), `q38|q38fn`, `ink`,
  `ink-fast`, `glimmer15[-128k]`, `nemochonk[-512k|-1m]` derive the serve from `<fam>-setup.json` in the
  state dir (`NOTENSOR_STATE_DIR` | `~/.notensor`) exactly like the original launcher; ports 23420
  (glimmer15 23430, nemochonk 23440); `NOTENSOR_DRY_RUN=1` prints the derived config; `NOTENSOR_QWEN4_ENGINE`
  points `q40` at any engine binary (e.g. a build tree). Config.json entries still work as before.
- `notstrata stop` — stop the tracked child PID plus any engine matching the original launcher's
  engine process patterns (kills by PID only, never a foreign holder)
- `notstrata status` — show active PID, URL, and portable root
- `notstrata ui [port]` — serve the embedded single-page dashboard at `http://127.0.0.1:PORT`

## Sensor Measurement Logs (same tool as the original)

Logs go where the original launcher puts them: `<state>/logs/engine-<family>-<YYYYMMDD>-<tag>.log`
(append mode, safe for child handles), with the per-request record derived beside it as
`requests-<engine-log-stem>.jsonl` — one JSON line per finished request carrying the original
serve.server schema (`time, duration_s, finish, prompt_tokens, reused, output_tokens,
reasoning_recoveries, reasoning_repeat_coverage, prompt_ms, decode_ms, decode_tok_s,
drafts_offered, drafts_accepted, hit_rate, pcie_share`). The engine-log tag is the quant
(`gsq3xxs` for the stock q40 pack), so logs are quant-scoped like the original's.

## Enforced Rules

- `ple_io: "ram"` is rejected (BF16 engram/PLE tables stay on NVMe, never RAM or pinned).
- Default `vram_reserve_mib: 2048`.
- Every path resolves relative to the executable's directory (except an explicit `models_dir` pointing to another drive).
- Existing `.ps1` / `.cmd` / `.sh` scripts in `terminal/` remain untouched until both Linux and Windows pass end-to-end.
