# Is Strata safe and private?

This page says what this fork downloads, where from, when it uses the internet, what stays on your PC and how the
downloads are checked. Everything here comes from reading the code of this checkout. Each section names the files, so
you or anyone you trust can check it. Where Strata does less than you might hope, the page says so.

## At a glance

- **Your chats, prompts, files, pictures and models stay on your PC.** They leave only when you choose it: you open
  the server to other devices or to the internet, or a connected agent searches the web or opens a page.
- **There is no telemetry.** The engine server, the Terminal CLI and the setup scripts send no usage data, no crash
  reports and no analytics, and there is no account to sign in to.
- **Starting and running a model never downloads anything.** Downloads happen in setup, which you start.
- **The server listens on your PC only.** Reaching it from another device needs an API key.
- **Once a model is downloaded, Strata runs without internet.** Starting, loading, serving and chatting need no
  connection. Only things you ask for use it.
- **Downloads are checked.** Every model file is downloaded from a pinned Hugging Face commit and checked against a
  fixed SHA-256 and size ([below](#how-downloads-are-checked)).
- **The code is open.** Anyone can read it, and security problems go to [SECURITY.md](../../.github/SECURITY.md).

## Does Strata phone home?

No. A search of the engine server (`terminal/serve/`), the Terminal CLI (`terminal/strata_cli/`,
`terminal/strata_control/`) and the setup scripts (`setup.sh`, `terminal/bin/notstrata`, `terminal/setup.py`) found
no analytics library, no crash reporter and no code that reports usage anywhere.

Some things sound similar and stay on your PC:

- The Monitor, `/metrics` and `/v1/telemetry` show hardware readings (temperature, speed, memory) to you. They are
  served from your own PC, and they need your API key when you set one.
- An engine or server crash is described in the engine log on your disk (`strata-<model>.log`). Nothing sends it. You
  decide whether to attach it to a bug report.

Like any download, each connection below shows the other side your IP address and the file you asked for.

## When Strata uses the internet

| What | Where it goes | When |
| --- | --- | --- |
| Model files, picture-reader and drafter files | huggingface.co, from pinned commits (or the mirror in `HF_ENDPOINT` if you set one) | When you run `notstrata setup` |
| ROCm/HIP runtime wheels | AMD's TheRock wheel index | When setup needs them and no system ROCm fits ([AMD_HIP.md](../arch/AMD_HIP.md)) |
| Python packages | PyPI (`terminal/requirements.txt`, pinned versions), or the staged runtime from python-build-standalone ([QUALIFICATION-KIT.md](../archive/QUALIFICATION-KIT.md)) | When `./setup.sh` builds the runtime |
| Remote tool servers (MCP) | The address you put in the run config | Only when you add one |
| An image link in an API request | The address in the link | Only when a program sends your server a request with an `http(s)` image link |

That is the full list found in the code. Some details:

- **Starting and serving never download.** `notstrata` and the engine fetch nothing once setup is done; setup is the
  only downloader, and it is a step you run. An already-complete download is resumed, not restarted.
- **The engine itself has no network code.** The part of Strata that runs the model (`src/`, `include/`) contains no
  networking. The serve's web page loads no fonts, scripts or trackers from the internet.

## What stays on your PC

- **Chats, prompts, attached files and pictures** are handled by the engine on your PC. Models are in the folder you
  chose (setup asks; `notstrata select` remembers it).
- **API keys** you put in the run config stay in that file on your disk. They are not encrypted; keep the file
  owner-only.
- **The server listens on `127.0.0.1`** by default, this PC only (`terminal/serve/server.py`, the `--host` option).
- **Sharing needs a key.** Without one the bare engine server only prints a warning if you open it to your network,
  so set one yourself in that case (the details are in [DETAILS.md](../arch/DETAILS.md#network-access)).
- **Programs you connect** (Claude Code, Codex, and so on) are separate programs with their own network behaviour. Strata
  does not control what they send.

The server also has browser protections (a host check, an origin check, no CORS by default). They are in
[SECURITY.md](../../.github/SECURITY.md#what-the-server-exposes).

## How downloads are checked

**Model files.** Every model file that `notstrata setup` downloads comes from a pinned Hugging Face commit and is
checked against a fixed SHA-256 and size, so the check needs no network. A file that does not match is reported and
the install stops; a file in your own folder is never deleted. A file whose size on the server is not the pinned size
stops the download before it starts.

- If the pinned version of a file is gone from Hugging Face, the install stops. It does not take the repository's
  current file instead. A tester can set `STRATA_ALLOW_UNPINNED=1` to take the current file anyway, without the check.
  It is off by default, and setup says so when it is set.
- `notstrata setup q40 --offline` verifies what is already on disk against the pins without touching the network. A
  file already on disk is taken on its CONTENT when it is this model's, whatever upload it is.
- The bundled Python runtime, when staged, is pinned by release and SHA-256 ([QUALIFICATION-KIT.md](../archive/QUALIFICATION-KIT.md)).

**Engines.** This fork has no engine downloads: `./setup.sh` builds the HIP engines from the checkout's source with
cmake. What you run is what you built; there is no release feed to trust.

**Updating.** There is no update feed either. `git pull` in the checkout, then `./setup.sh` (it rebuilds engines when
their source changed).

**What the checks do not cover.** They catch a damaged or swapped download. They cannot protect you if the pinned
source itself (the model repository, the runtime release) has been replaced by someone who controls it.

## Open source and reporting a problem

Strata is MIT-licensed and the code is in this checkout; upstream lives at
[github.com/Niko1221/Strata](https://github.com/Niko1221/Strata). Read it, build it and compare. Strata has not had
an outside security audit yet.

To report a security problem, use GitHub's private reporting (the repository's **Security** tab), as described in
[SECURITY.md](../../.github/SECURITY.md).

## Where to check this in the code

| Topic | Files |
| --- | --- |
| Model downloads and pins | `terminal/bin/notstrata`, `terminal/strata_control/`, `terminal/setup.py` |
| The engine server (listening, keys, CORS) | `terminal/serve/server.py` |
| ROCm/HIP checks and builds | `terminal/strata_control/rocm_check`, `setup.sh`, `terminal/bin/notstrata` |
| MCP tools | `terminal/serve/server.py` (the `mcp_servers` config keys) |
