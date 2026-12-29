# The command line: serve, watch and connect apps

This fork's one-command entry point is the **`notstrata`** launcher (installed by `./setup.sh`). The upstream
Terminal CLI (`strata`) also lives in this checkout and is what you use for `strata connect` and
`strata monitor`; its installed-Terminal flows (the one-line installer, `strata launch`, presets and the
update feed) belong to [upstream Strata](https://github.com/Niko1221/Strata) and are not carried here.

## Serve: the `notstrata` launcher

```sh
./setup.sh --check        # once: ROCm/HIP packages - names what is missing, with install hints
notstrata setup q40 -i    # the interactive setup: ask, download, build, write the config
notstrata q40             # serve on http://127.0.0.1:23420/v1 (OpenAI-compatible) - vision on
notstrata doctor          # any time: the all-model summary; per model: notstrata doctor q40
```

| Command | What it does |
| --- | --- |
| `notstrata q40` | Serve Qwen4-35B-A3B: 256K context by default (`--max-context 262144 --kv-resident 32768`), the quant `setup q40` saved |
| `notstrata q40-512k` / `q40-1m` | The 512K / 1M context presets (the context is its own token after the preset) |
| `notstrata q38` (or `q38fn`) | Serve Qwen3.8-Flash-Next at its measured posture |
| `notstrata ink` / `ink-fast` | Inkling-2-Mini: the quality engine (upstream's engine) / the speed engine (the fork's) |
| `notstrata setup <model>` | Per-model setup; `-i` asks, without it the manifest defaults run zero-question |
| `notstrata models` | Scan the models root: candidates, connectors, engrams (`tidy` / `sort` plan and apply the simple layout) |
| `notstrata use <N\|NAME\|DIR>` | Select the model to serve (persists across launchers) |
| `notstrata doctor` | Verify every path and tool the launch needs; `doctor q38` reports per model what is on disk |
| `notstrata stop` | Stop this repo's engine/server/vision processes |
| `notstrata heal` | Stop, kill orphans, free the port, wait for VRAM+RAM drain; never starts a session |
| `notstrata ram status\|free\|reserve` | The arena's hugepage pool (`free`/`reserve` take the engine down/up) |
| `notstrata build` / `build-q4` / `pack` | The verified HIP build; the q4 engine; the Flash-Next pack |
| `notstrata -p PORT` | Listen port (default 23420) |

Modifiers on any serve: `no-vision` (vision is on by default), `vision`, `video` / `video=native` /
`video=frames` / `no-video`; `--drafter dflash2|mtp|none` picks the speculative drafter for one q40 serve.
`NOTENSOR_DRY_RUN=1` prints the derived launch config and exits without starting an engine. The models root
is resolved from `--models DIR`, `$MODELS_ROOT` / `$NOTENSOR_MODELS`, `~/.notensor/models-dir` (set by
`notstrata select`) or `./models`. The defaults encode the reference box (RX 6800 16 GB, gfx1030, 64 GB RAM);
on other hardware, run it, measure it, and only trust it once your numbers align.

## Watch: `strata monitor`

From a checkout, the Terminal CLI points at a running server and opens the text monitor:

```sh
terminal/bin/strata monitor --url http://127.0.0.1:23420
```

(If `terminal/.venv` is missing, run `./setup.sh` first, or set `STRATA_PYTHON` to a Python 3.10+.) The
command reference for the CLI is [TERMINAL.md](TERMINAL.md).

## Connect your apps: `strata connect`

`strata connect` lists OpenCode, Codex CLI, Claude Code, oh-my-pi (`omp`), pi, Hermes Agent and OpenClaw.

```sh
strata connect opencode           # print the file and environment, with address, key, model and context filled in
strata connect opencode --write   # write it after asking; anything replaced is backed up
strata connect opencode --check   # send one prompt and one tool call the way that app does
strata connect opencode --check --output json
```

| Flag | What it does |
| --- | --- |
| `--url URL`, `--key KEY`, `--key-env NAME` | The server address and key. Default: the running launch, else `http://127.0.0.1:8080` (the fork's `notstrata` serve is on port 23420 unless `-p` changed it). |
| `--model NAME`, `--context SIZE` | The model name the server reports and the context it started with. Default: the running launch's, else 32k. |
| `--yes`, `--show-key` | Do not ask before `--write`; print the real key instead of a masked one. |

With `--output json` the object has the file and environment fields, `checks` (one entry per check with `name`, `ok`, `detail`,
`seconds`) and `checked_server`. `ok` is true only when both checks passed. The exit code is 0 when both worked and 1 otherwise;
then `error` says which check failed or that the server could not be reached.

Each configuration was tested against a Strata server at 32K context. Known limits are printed in plain words, for example:
Claude Code needs `CLAUDE_CODE_MAX_CONTEXT_TOKENS`; OpenCode needs `limit.input`; Hermes refuses context sizes under 64K unless set up
as the config does; OpenClaw needs Node 24.16 or newer.

## Models you already have

`strata models list` looks in these places (one function, `terminal/strata_control/discovery.py`):

- the folder you name with `--install-dir` or `STRATA_INSTALL_DIR` (then only that one)
- the Terminal's own folder
- folders earlier installs remembered in `settings.json`

`strata models import PATH --plan` recognises supported file sets, also under another name when the header
matches. It says which run config, prepared pack, draft layer and picture reader already exist. Nothing is
copied or moved.

`strata models explain NAME` shows where the CLI looks for that model's files: the data folder it uses, each
folder name it tries, and whether it is there. `--output json` prints the same as JSON. It only reads folder
names and file sizes.
