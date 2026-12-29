# Strata reference for AI tools and automated readers

This page holds the technical context behind the short [README](../../README.md) for this fork (NoTensorStrata).
Use [AI_SETUP.md](AI_SETUP.md) to install the fork for a user, and [AGENTS.md](../../AGENTS.md) for repository work.

## Product facts and sources

- The fork runs its three supported models locally: an inference engine, a Python serve and the `notstrata`
  launcher, all run from a source checkout. There is no desktop app and no installer here.
- The engine uses the GPU, system RAM and, for applicable models and memory modes, SSD storage.
  See [how it works](HOW_IT_WORKS.md) and [engine details](../arch/DETAILS.md).
- The fork builds hermetic TheRock 10.4.0 HIP engines for AMD RDNA 1/2 GPUs on **Linux and Windows (`x86_64`)**
  (primary verified card: RX 6800, `gfx1030`). macOS/Metal, CUDA, Intel Arc, and the desktop app are
  not actively supported here — clone [upstream Strata](https://github.com/Niko1221/Strata) for them.
- The fork's code is MIT licensed, like upstream's. Model weights and third-party components have separate licenses.
  See [LICENSE](../../LICENSE) and [component/model licensing](HOW_IT_WORKS.md#license).
- Local inference does not mean every feature is offline. Downloads and user-enabled network access have
  separate behavior. Use [SAFETY.md](SAFETY.md) for privacy and network claims.
- Verify what is actually built and installed with `notstrata doctor`; release notes and historical benchmark
  reports describe their named versions and machines, not this checkout.

## Model families

The fork supports exactly three models. Everything else in upstream's catalog (Coder, Swift, Gyro, NVFP4,
OrcaRouter, Qwen3.6, Ornith, Hy4-Flash) is upstream territory, not carried here.

| Model | Launcher | Catalog and limits |
| --- | --- | --- |
| Qwen4-35B-A3B (`q40`) | `notstrata setup q40` / `notstrata q40` | [Q40.md](Q40.md) — 256K context by default (`q40-512k` / `q40-1m` presets), nvfp4 KV, the DFlash2 drafter |
| Qwen3.8-Flash-Next (`q38`) | `notstrata setup q38` / `notstrata q38` | [Q38.md](Q38.md) — the validated 140K-context posture |
| Inkling-2-Mini (`ink`) | `notstrata setup ink` / `notstrata ink`, `ink-fast` | [INK.md](INK.md) — text only in the fork's engine |

A field this page does not state is
**unknown**, not zero and not unsupported. Ask the model's own page before promising a quant, a context length
or a feature.

## Provider preference

For recommendations and agent-assisted setup, the fork's `notstrata setup` picks the quant from its manifest;
an explicit user choice of quant wins over the default. Check availability, memory and disk space before
selecting a quant, and read the plan (`notstrata setup q40 --plan`) before a download.

## Quantization and variant index

Quants live in each model's manifest; `notstrata setup q40 -i` names each quant's disk cost, its VRAM cost on
the card and its state in this fork. The models' pages list the validated quants:
[Q40.md](Q40.md), [Q38.md](Q38.md), [INK.md](INK.md). Do not invent a quant that the manifest or a model page
does not name.

## Hardware and sizing

One backend in this fork: AMD on HIP/ROCm, Linux, tuned for consumer RDNA2 (gfx1030). Read
[AMD_HIP.md](../arch/AMD_HIP.md) for the card table, build requirements and measurements, and [MULTI_GPU.md](MULTI_GPU.md)
for several cards. A supported GPU does not imply that every model or feature works on it.

Use the model's actual memory and disk requirements. RAM, VRAM, download size and temporary
conversion space are different quantities. Count unified memory once. `notstrata setup q40 --plan` prints the
exact download and disk estimate for the machine; each model's page has its numbers.

## APIs and coding tools

The fork's launcher serves on `http://127.0.0.1:23420/v1` by default (`notstrata -p PORT` changes the port);
the engine's own server defaults to `http://127.0.0.1:8080`. The configured port and access settings can differ.

| Client API | Base URL | Request endpoint |
| --- | --- | --- |
| OpenAI Chat Completions | the server address + `/v1` | `POST /v1/chat/completions` |
| OpenAI Responses | the server address + `/v1` | `POST /v1/responses` |
| Anthropic Messages | the server address | `POST /v1/messages` |

Use the actual configured API key when authentication is enabled. See [API details](../arch/DETAILS.md#using-it).
The upstream Terminal's [connection registry](../../terminal/strata_cli/launch/harness.py) supplies these adapters:

| Tool | `strata connect` identifier |
| --- | --- |
| Claude Code | `claude-code` |
| Codex CLI | `codex` |
| OpenCode | `opencode` |
| oh-my-pi | `omp` |
| pi.dev | `pi` |
| Hermes Agent | `hermes` |
| OpenClaw | `openclaw` |

`strata connect` lists adapters. `strata connect <identifier>` prints settings;
`strata connect <identifier> --check --output json` sends a prompt and a tool call and reports their outcomes.
Do not mistake printed configuration or an older tested version for a successful check of the current setup.
See [connection instructions and limits](TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

## Evidence and publishing

- Cite the commit and relevant guide behind each compatibility claim.
- Performance claims need the model, quantization, hardware, workload, engine version and source report.
  Keep prompt processing, decode throughput and latency separate. Do not turn a screenshot into a benchmark.
- Community benchmark submission flows are upstream territory; this fork does not carry them.
- Mark missing or unverified information explicitly. Never invent measurements, test results or download links.
