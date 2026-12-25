# Windows tooling (`setup.cmd` / `notstrata.cmd`)

Everything the Windows box needs to install prebuilt binaries, build from source hermetically against TheRock `10.4.0`,
generate hardware-adaptive configs, and benchmark all five model families. Full guide: `docs/WINDOWS.md`.

Paths come from environment variables so nothing is hard-wired to one box:

| variable | meaning | default |
|---|---|---|
| `NOTENSOR_WIN` | Windows work directory (venv, logs, generated `*-windows.json` configs) | `C:\notensor-windows` |
| `NOTENSOR_MODELS` | Models root directory (auto-scanned by `setup.cmd` / `windows_configs.py`) | none (pass `-Path` / `-Models`) |
| `NOTENSOR_THEROCK_ROOT` | Path to an unpacked TheRock `10.4.0` tree (optional when using `-PrebuiltZip`) | auto-discovered |

| file | what it does |
|---|---|
| `vcvars_env.cmd` | Imports VS 2022 Build Tools environment (called by `build-env.ps1`) |
| `build-env.ps1` | Build shell helper: strips stray quotes in `PATH`, imports vcvars, activates TheRock venv, sets `ROCM_HOME` / `HIP_PATH` |
| `build-windows.ps1` | Builds `q4_lite`, `flash_next`, `glimmer`, `nemochonk`, `vision_hip`, or `all` hermetically via TheRock Clang (`-Profile <name>`, `-Arch gfx1010;...;gfx1035`) with side-by-side DLL staging |
| `package-artifacts.ps1` | Packages deduplicated Windows prebuilt release zip + `manifest.json` + `SHA256SUMS.txt` |
| `install-prebuilt.ps1` | Verifies SHA-256 of every file in a prebuilt zip and installs runtime + engines via NTFS hardlinks |
| `enable-large-pages.ps1` | Grants `SeLockMemoryPrivilege` (2 MiB Large Pages) via `secedit` + UAC (`-DryRun` supported) |
| `run-q40.ps1` | Starts `q40` serve (`--kv nvfp4`, `--pcie-frac 0`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_SH_STREAM=0`, `--vram-reserve-mib 2048`) |
| `run-q40-1m.ps1` | Same posture with `--max-context 1048576` (KV streaming: 32,768 cells resident per QSA layer) |
| `bench_windows_tuning.py` | Posture sweep helper; reads model paths from `NOTENSOR_MODELS` |
| `bench_1m_windows.py` | 1M-context bench helper; reads model paths from `NOTENSOR_MODELS` |

`setup.cmd` automatically installs `%USERPROFILE%\.local\bin\notstrata.cmd` and adds it to your User `PATH` (pass `-NoPath` to opt out).
