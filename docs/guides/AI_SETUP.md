# Set up Strata for a user

Use this guide when a user asks an AI agent to install this fork (NoTensorStrata). The fork installs from a
**source checkout** only — there is no installer, no desktop app and no one-line install here; those belong to
the upstream project ([upstream Strata](https://github.com/Niko1221/Strata)). The fork serves five models on
Linux and Windows with AMD GPUs through HIP/ROCm, tuned for consumer RDNA2 (gfx1030): Qwen4-35B-A3B (`q40`),
Qwen3.8-Flash-Next (`q38`) and Inkling-2-Mini (`ink`, served by `notstrata ink` / `notstrata ink-fast`).

Model availability, quants and API details are in [AI_REFERENCE.md](AI_REFERENCE.md).

## 1. Check the computer and the requested model

- Check OS, CPU architecture, graphics cards, driver, available RAM/VRAM and free disk space. The fork runs on Linux and Windows (`x86_64`) with an AMD RDNA 1/2 GPU via hermetic TheRock 10.4.0 (macOS/Metal removed). AMD cards, their
  architectures and their limits: [AMD_HIP.md](../arch/AMD_HIP.md).
- Model support is separate from hardware support. The five supported models are
  [Qwen4-35B-A3B](Q40.md), [Qwen3.8-Flash-Next](Q38.md), [Muse Glimmer 1.5 30B](GLIMMER15.md), [NemoChonk-Nano 95B-A7B](NEMOCHONK.md), and [Inkling-2-Mini](INK.md); each model's page has
  its hardware notes, quants and limits. Anything else is upstream territory — say so instead of promising it.
- Check the **chosen quant's** memory and disk needs; do not reuse one model's estimate for another.
  `notstrata setup q40 --plan` prints the exact download and disk estimate for the machine without changing
  anything. Unified memory is one pool, not RAM plus VRAM. A completed download does not establish that a model
  can run.
- Keep the default local-only access. Share the server over a network only when the user asks; recommend an API
  key beyond localhost (see [DETAILS.md](../arch/DETAILS.md#network-access)) and explain any deliberate use of a
  no-key setup.
- Explain substantial downloads and follow the user's existing authorization and network/storage constraints.
  Do not install drivers or system build tools as an unannounced side effect of a normal setup run.

## 2. Get the source checkout and run setup

Clone the fork's checkout, enter its folder, then:

```sh
./setup.sh --check        # ROCm/HIP packages - names what is missing, with install hints
./setup.sh                # installs the notstrata launcher into ~/.local/bin (re-running is safe)
```

`./setup.sh --check` runs on any Python; setup itself builds `terminal/.venv` (Python 3.10+ with pip) or uses
the bundled runtime if one is staged (`terminal/python/` — [QUALIFICATION-KIT.md](../archive/QUALIFICATION-KIT.md)).
On Debian and Ubuntu, setup can offer to install missing system packages through `sudo apt`. Confirm with
`notstrata doctor` (it verifies every path and tool the launch needs).

## 3. Select the model and quant, and inspect the plan

Each model has one setup command; the quant is chosen per model:

| Model | Setup |
| --- | --- |
| Qwen4-35B-A3B | `notstrata setup q40 -i` (interactive) or zero-question on the manifest defaults |
| Qwen3.8-Flash-Next | `notstrata setup q38` |
| Inkling-2-Mini | `notstrata setup ink` |

`notstrata setup q40 -i` asks — where the model files live, online/offline, the quant (what each costs on disk
and in VRAM on the card), the drafter, the vision — and ONE confirmation of the machine's recommended memory
settings, then downloads from pinned Hugging Face commits (SHA-256 verified) and writes the config. Without
`-i` the same command runs zero-question on the manifest defaults. `notstrata setup q40 --offline` verifies
what is already on disk against the pins without touching the network. A model file already on disk is taken
on its CONTENT when it is this model's, whatever upload it is.

Check the resolved quant, storage folder, context and missing downloads before continuing. If a needed
artifact is missing, say exactly what is missing; do not continue as though compatibility were confirmed.

## 4. Start it

```sh
notstrata q40             # serve the selected model at its measured posture (vision on)
```

Other forms: `notstrata q38` (or `q38fn`), `notstrata ink` / `ink-fast`, `q40-512k` / `q40-1m` for the bigger
q40 contexts, `no-vision` / `video` / `video=frames` as modifiers, `notstrata parallel` for two slots,
`notstrata -p PORT` for another port, `NOTENSOR_DRY_RUN=1` to print the derived launch config without
starting an engine. The server is OpenAI-compatible; the fork's default address is `http://127.0.0.1:23420/v1`.

Keep the launch process alive during model acquisition; large downloads and preparation can take a long time.
Repeating an interrupted setup resumes completed work.

## 5. Verify the running service

```sh
notstrata doctor          # the all-model summary; per model: notstrata doctor q40
curl -fsS http://127.0.0.1:23420/v1/models
```

Check the printed address and model, then query `/health` and `/v1/models` at that address (the fork serves on
port 23420 by default). Confirm the model is loaded, then send a real request. Report a model that downloaded
but did not start as downloaded, not installed and verified. `notstrata stop` stops a running serve;
`notstrata heal` stops, frees the port and prints state without starting anything.

## 6. Connect a tool

The serve speaks OpenAI Chat Completions and Anthropic Messages (see
[DETAILS.md](../arch/DETAILS.md#using-it) for the endpoints and the thinking levels). Point the client at the server
address plus `/v1` (OpenAI-compatible) or the server root (`/v1/messages`, Anthropic-compatible). Use the
actual API key when one is configured. The upstream Terminal's `strata connect` can also write tool
configurations; see [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

## 7. Handoff, update or stop

Tell the user which model is running, where its files are, its address, any limitations, and how a check went.

```sh
notstrata stop            # stop this repo's engine/server/vision processes
notstrata ram status      # the arena's hugepage pool (ram free / ram reserve)
```

Updating is `git pull` in the checkout, then `./setup.sh` (it rebuilds engines when their source changed).
Show credentials only to the intended user; redact them from shared logs and reports.

## 8. What is not here

The desktop app, installers, `strata launch`, macOS/Metal/CUDA/Intel
paths and the upstream model catalog belong to [upstream Strata](https://github.com/Niko1221/Strata) — this
fork does not carry them. Do not pass upstream-only flags to `notstrata`, promise a build will support an
unknown model, or describe an upstream command as a fork command.
