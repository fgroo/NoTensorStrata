# Install Strata

This fork installs from a **source checkout** only. There is no installer, no desktop app and no one-line install
in this repository — those belong to the upstream project: clone
[upstream Strata](https://github.com/Niko1221/Strata) for them. Five models are supported on **Linux and Windows (`x86_64`)** with AMD RDNA 1/2 dGPUs through the
hermetic TheRock 10.4.0 HIP stack (primary reference: RX 6800, `gfx1030`): [Qwen4-35B-A3B](Q40.md) (`q40`),
[Qwen3.8-Flash-Next](Q38.md) (`q38`), [Muse Glimmer 1.5 30B](GLIMMER15.md) (`glimmer15`),
[NemoChonk](NEMOCHONK.md) (`nemochonk`), and [Inkling-2-Mini](INK.md) (`ink`).
macOS/Metal is not supported.

## What you need

- Linux or Windows (`x86_64`) with an AMD RDNA 1/2 GPU. On Linux, `./setup.sh --check` checks prerequisites; on Windows, see [WINDOWS.md](WINDOWS.md) (`setup.ps1`). `notstrata doctor`
  reports what it sees per card.
- ROCm/HIP packages. The fork builds the HIP engines; it does not use CUDA, Metal or SYCL.
- A C++ compiler and git for the engine build (`sudo apt install build-essential git` on Debian and Ubuntu; setup can
  offer to install missing system packages there).
- RAM and disk per model: the reference box runs on 64 GB of RAM. Each model's page has the numbers
  ([Q40.md](Q40.md), [Q38.md](Q38.md), [INK.md](INK.md)). `notstrata setup q40 --plan` prints the exact download and
  disk estimate for your machine without changing anything.

## Quick start

```sh
./setup.sh --check        # once: ROCm/HIP packages - names what is missing, with install hints
./setup.sh --path DIR -i  # the interactive setup: it looks in DIR first, then asks only what is missing
notstrata q40             # serve on http://127.0.0.1:23420/v1 (OpenAI-compatible) - video and images on
notstrata doctor          # any time: the all-model summary; per model: notstrata doctor q40
```

The setup reads the folder before it asks anything (the scan-first order): what is already built (packs, trunks,
drafters), what lies there as raw shards, which precision the n-gram table really carries (a folder holding the
BF16 table is told as such, not silently "corrected" to Q8_0). Its defaults come from that scan - the built quant
is the default, a folder that already holds everything needs no network, and a file that would be overwritten is
preserved aside (`<name>.kept`) instead. `--path DIR` (the same as `--models DIR`) says the folder up front and is
never second-guessed; without it, the interactive wizard opens a folder dialog on a desktop (zenity/kdialog) and
falls back to a typed path on a plain TTY.

`./setup.sh` installs this tree's launcher into `~/.local/bin` (re-running it is safe) and forwards
`./setup.sh q40`, `q38`, `ink` and `ink-fast` to it. `notstrata setup q38` and `notstrata setup ink` run
zero-question on their manifests' defaults; `notstrata setup q40 --offline` verifies what is already on disk
against the pins without touching the network - a finished install (the pack and the trunk are built) is accepted
as installed, even when the input shard it was built from is gone. `notstrata stop` stops a running serve. Each
model's page has the full instructions: **[Qwen4-35B-A3B](Q40.md) · [Qwen3.8-Flash-Next](Q38.md) · [Inkling-2-Mini](INK.md)**.

## Updating

In the checkout: `git pull`, then `./setup.sh`. It compiles the engines again when their source changed; if the
compile fails it says so and keeps the engines you had.

## Where things are stored

| Item | Default location |
| --- | --- |
| Setup state, per model | The state dir: `~/.notensor/` (`NOTENSOR_STATE_DIR` overrides - this tree's own commands default to `~/.notensor-dev/`, so a dev test never touches the live install's state) |
| Run configs and launch scripts | Born by setup into the state dir - the tree itself ships zero machine config |
| Models, packs and draft data | The models folder (`--path DIR` / `notstrata select DIR` / the folder dialog; recorded in the state dir's `models-dir`) |

## More options

- [Build or run from a source checkout](SOURCE_INSTALL.md)
- [AMD / HIP details](../arch/AMD_HIP.md) and [multiple GPUs](MULTI_GPU.md)
- [Model and quantization choices](MODELS.md)
- [Troubleshooting and logs](TROUBLESHOOTING.md)
