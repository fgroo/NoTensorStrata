# Install and build from a source checkout

A source checkout is the only install form this fork documents. Use this guide to set one up or to work on the
code. To just use the fork, this page and [INSTALL.md](INSTALL.md) are the same route: `./setup.sh`, then the
`notstrata` launcher.

The checkout's entry points are `./setup.sh` and the `notstrata` launcher it installs (the wrapper forwards
`./setup.sh q40`, `q38`, `ink` and `ink-fast` to the launcher). They may install dependencies, prepare model
files and build the engines. Check [model requirements](MODELS.md) before downloading.

## Quick start

| I want to | Run in the source folder |
| --- | --- |
| Set up (Linux) | `./setup.sh` ([steps](#from-source-linux)) |
| A source build to test a change | `./setup.sh --build --no-start` ([steps](#build-from-git-to-try-a-pull-request-or-change-the-code)) |
| An update | `git pull`, then `./setup.sh` ([steps](#updating)) |

## From source: Linux

Clone the checkout, enter its folder, then run:

```bash
./setup.sh
```

On Debian and Ubuntu, the wrapper can offer to install missing system packages through `sudo apt`.
Other distributions need the equivalent dependencies installed first. Python dependencies use the checkout's
`terminal/.venv`. The fork's engines are HIP/ROCm builds for AMD cards; it does not use CUDA, Metal or SYCL.
See [Linux details](../arch/DETAILS.md#linux) and the [HIP backend guide](../arch/AMD_HIP.md).

Nix/NixOS users can enter the supplied development environment:

```bash
nix develop -c ./setup.sh
```

### Build from git (to try a pull request or change the code)

```bash
git clone <this fork's checkout URL>
cd <the checkout folder>
./setup.sh --build --no-start
```

`--build` requests a source engine rather than a ready-made one. `--no-start` prevents serving;
this is still setup and can download and prepare a model. Inspect the printed paths and generated config before
claiming to have tested a code change. A released engine cannot validate changes to your local C++ files.

For a direct HIP build, with the ROCm compiler and libraries installed:

```bash
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030
cmake --build build --target strata -j8
```

The architecture list and the per-card requirements are in [AMD_HIP.md](../arch/AMD_HIP.md#build).

Run against the resulting binary and the matching model config.

For the Terminal monitor from a checkout:

```bash
.venv/bin/pip install -r terminal/requirements-monitor.txt
STRATA_PYTHON="$PWD/.venv/bin/python3" terminal/bin/strata monitor --url http://127.0.0.1:8080
```

## AMD cards

`./setup.sh` detects supported Radeon cards and compiles the HIP engine for the card's architecture.
Build dependencies, architecture support and measurements are in [AMD_HIP.md](../arch/AMD_HIP.md).

Do not assume every AMD card, quantization or feature has been validated. Follow the backend guide.

## Two or three cards

Source setup uses `--gpus` to select multiple cards of the same supported backend:

```bash
./setup.sh --gpus 0,1
```

Main/Helper roles, memory limits and measurements are in [MULTI_GPU.md](MULTI_GPU.md).
Several cards are not always faster than one; measure the workload you care about.

## Updating

Stop the running engine before replacing it. In the checkout: `git pull`, then `./setup.sh`. It compiles the
engines again when their source changed; if the compile fails it says so and keeps the engines you had.
A source checkout that cannot `git pull` (an old clone with cleaned-up history) needs a fresh clone; back up
local work first. Preserve your configs and data location when moving between checkouts.

If you changed engine code, rebuild it and verify the executable path again. The presence of updated source files
is not evidence that a running engine contains those changes.

## Where things are stored

Source setup writes model run configs (`strata-<model>.json`), launch scripts (`run-<model>.sh`) and
logs in the checkout. Models, packs and draft data normally go in `Strata-data` beside it, or the location selected
with `--data-dir`. Dependencies and build products stay in the source installation.

Back up a config before editing it: setup can rewrite the fields it owns. Do not publish API keys or private paths in logs.

## Setup's questions

`notstrata setup q40 -i` asks about storage, online/offline, the quant, the drafter, the vision and one
confirmation of the recommended memory settings; `notstrata setup q38` and `notstrata setup ink` run
zero-question on their manifests' defaults. Read the proposed download, memory use and settings before accepting.

## Options without questions

Run the wrapper with `--help` for the complete options. Common examples:

```bash
./setup.sh --check             # ROCm/HIP packages - names what is missing, with install hints
notstrata setup q40 --plan     # the download and disk estimate, nothing changes
notstrata setup q40 --ctx 32768
```

`--yes` accepts setup's recommended answers and can start large downloads. Use it only after choosing the pack
and storage location. Keep setup flags (`--gpus`, numeric contexts) separate from raw engine options.
