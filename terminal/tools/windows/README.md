# Windows tooling (the Windows port, 12.12.2026)

Everything the Windows box needs to build, run and bench the fork. The guide is `docs/WINDOWS.md`; this folder is the
machinery. The build itself is the documented manual flow (a venv with TheRock's nightly ROCm wheels, `build-env.ps1`
dot-sourced, then the cmake block below) - the setup script is Linux-only. Paths come from two environment variables
so nothing is hard-wired to one box:

| variable | meaning | default |
|---|---|---|
| `NOTENSOR_WIN` | the Windows work directory (venv, logs, build dirs, your posture JSONs) | `C:\notensor-windows` |
| `NOTENSOR_MODELS` | the models root (wherever the model files are on your machine) | none - the bench scripts require it |

The launchers locate this repo from their own position - clone it anywhere. Only the machine things live under
`NOTENSOR_WIN`: the venv, the logs, and your posture JSON.

| file | what it does |
|---|---|
| `vcvars_env.cmd` | prints the VS 2022 Build Tools environment (called by `build-env.ps1`, which looks next to itself first) |
| `build-env.ps1` | the build shell: strips the stray `"` some installs leave in `PATH`, imports vcvars, activates the TheRock venv, sets `ROCM_HOME` / `HIP_PATH` / `PATH` (`rocm-sdk path`) - dot-source it before `cmake` |
| `build-windows.ps1` | builds `strata` + `tune_rocblas` via TheRock Clang after running `therock --check-build` |
| `enable-large-pages.ps1` | grants `SeLockMemoryPrivilege` via `secedit` + UAC (no `lanmanserver` needed; `-DryRun` supported) |
| `run-q40.ps1` | starts the q40 serve (DFlash2, TheRock rocBLAS tuning, vision + video) on `-Port` (default 8080) with the winner posture of the 12.12. sweep (`STRATA_SH_STREAM=0`, `STRATA_VERIFY_ASYNC_LAUNCH=1`, `GPU_ENABLE_PAL_SDMA=1`, `--vram-reserve-mib 1408`) |
| `run-q40-1m.ps1` | the same with `--max-context 1048576` (KV streaming: 32,768 cells resident per QSA layer, the rest pinned RAM) |
| `bench_windows_tuning.py` | the posture sweep of the 12.12. record (starts the engine itself, parses the serve log) - the reproducer; reads the model paths from `NOTENSOR_MODELS` |
| `bench_1m_windows.py` | the 1 M-context bench of the 12.12. record (short / 2K / 8K / 48K, KV-hit lines) - the reproducer; reads the model paths from `NOTENSOR_MODELS` |

The serve's posture JSON (the serve config the launchers read with `-Config`, default `$NOTENSOR_WIN\q40-windows.json`)
is a work-dir file, not a repo file: write yours for your machine's model paths - the launchers only carry the
environment switches, never paths.

The usage gates live in the dev tree's `terminal/tools/perf/` (not part of a release tree): `vision_video_smoke.py
--port N` (images + video against a running serve) and `longctx_probe.py --mode fresh --ctx 2000,8000,48000,...` (any
context the posture allows). Those are the usage gates; the two bench scripts here document how the Windows numbers in
the release record were taken.

Build (from the repo root, in a PowerShell with `build-env.ps1` dot-sourced):

```powershell
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" `
  -DCMAKE_C_COMPILER="$env:ROCM_HOME\lib\llvm\bin\clang.exe" -DCMAKE_CXX_COMPILER="$env:ROCM_HOME\lib\llvm\bin\clang++.exe" `
  -DCMAKE_HIP_COMPILER="$env:ROCM_HOME\lib\llvm\bin\clang++.exe" -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030 `
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_MMQ=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build-q4lite --target strata
```
