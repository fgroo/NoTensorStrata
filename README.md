<p align="center">
  <img src="docs/lisa-su-portrait.svg" alt="Lisa Su holding an AMD Radeon 6000 card" width="440">
</p>

<h3 align="center">Strata tuned for consumer AMD RDNA2 — very fast and fun, but still not very simple.</h3>

**Three models, supported:** [Qwen4 35B A3B](docs/Q40.md) (`q40`),
[Qwen3.8-Flash-Next](docs/Q38.md) (`q38`) and [Inkling-2-Mini](docs/INK.md) (`notstrata setup ink`,
served by `notstrata ink` / `notstrata ink-fast` — the quality and the speed engine).
For anything else, clone the [upstream](https://github.com/Niko1221/Strata) — this fork does not carry it.
This fork is MIT like upstream.

## Highlights

On one RX 6800 16 GB + Ryzen 7 5800X3D + 64 GB DDR4 — three consecutive clean runs of the gate per
model, output token-for-token identical, all numbers tok/s. (The gate is the scored benchmark protocol —
math, facts, the long-context needle — every cut must pass; the runs held 0 ms GPU eviction **with the
[host-memory reservation](docs/HOST-MEMORY.md) in place**.)

| model (quant) | prefill 8K | prefill 32K | decode short | decode 16K | decode 72K | VRAM peak |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (UD-IQ3_XXS) | 2,097–2,098 | 2,080–2,081 | 113.3–114.7 | 94.7–106.5 | 81.4–89.9 | 15.57 GiB |
| **Qwen3.8-Flash-Next** (UD-IQ1_S) | 976 | 933 | 68.2 | 59.2 | 59.9 | 15.3 GiB |

Real agent traffic (thinking text) reads 72–113 tok/s on Qwen4 35B A3B, 48–57 tok/s on
Qwen3.8-Flash-Next. The KV cache is nvfp4 on every context - the format comparison run (fp16 / int8 /
q4_0 / nvfp4, same config): nvfp4 the fastest on every decode row, all formats PASS every gate. The Flash-Next row is its validated 2026-12-03 posture (140K context) — the engine
unchanged since; Qwen4-35B-A3B is this cut's gate (256K context, the DFlash2 drafter).

New in this fork:

- **RDNA2 kernels** — EXPDEC expert kernels, the IQ1/IQ2 expert family, the Wave32 DFlash2 Q4 GEMM; every change
  verified bitwise identical before it ships — the per-quant coverage: [docs/OPTIMIZED-QUANTS.md](docs/OPTIMIZED-QUANTS.md)
- **Recommended defaults (`q40`)** — **NVFP4 KV cache** (`--kv nvfp4`: fastest on decode and ~3.5× smaller host KV RAM than `fp16`), **RAM KV streaming** (`--kv-resident 32768` on discrete GPUs with >32K context so more experts fit in VRAM), and **elastic GPU vision on by default** (`1,344 MiB` HIP pad, unloaded when idle with CPU fallback; `no-vision` disables it for one boot)
- **Hermetic TheRock 10.4.0 stack** — self-contained RDNA1+2 runtime bundles (`gfx1010..1012;gfx1030..1032`) with `DT_RPATH` / side-by-side DLLs (no `/opt/rocm` or `rocm-7.2.4` fallback needed), V2 content-addressed `rocBLAS` tuning tables, and `notstrata tune` for adaptive flag sweeps
- **DFlash2 speculative decoding** (lossless by construction: the verifier decides every token) and **256K
  context by default** for q40 (`q40-512k` / `q40-1m` presets) — `--kv fp16` restores the exact cache
- **Video and image input on by default** — videos as temporal pairs (the model sees frame order), `file://` or
  base64, no flags; `video=frames` / `no-vision` to change it. The picture reader runs on the GPU where ROCm's
  build packages built it, unloaded after an idle spell; the CPU reader is the fallback
- **A cleaner setup & upgrade flow** — templated configs, per-model manifests and state isolated in `~/.notensor/`,
  and backup-safe config migration (`notstrata migrate --check` / `--apply`) so upgrades refresh stale keys automatically

## Set up

`notstrata setup` is the CLI setup: `notstrata setup q40 -i` asks — where the model files live (a folder
dialog on a desktop, a typed path on a TTY), online/offline, the quant picker in plain words (what each quant
costs on disk, how much of it lives in VRAM on your card, its state here), the drafter, the vision, and ONE
confirmation of this machine's recommended memory settings — then downloads from pinned Hugging Face commits
(SHA-256 verified; a file already on disk is taken on its CONTENT when it is this model's, whatever upload it
is), builds and writes the config. The n-gram table is answered silently (the model's own). Leave `-i` off and
the same command runs zero-question on the manifest defaults.
`notstrata setup q38` / `notstrata setup ink` write those models' setup state (zero questions either
way); `notstrata doctor q38` reports exactly what is on disk and what is missing.

```sh
./setup.sh --check        # ROCm/HIP packages - names what is missing, with install hints
notstrata setup q40 -i    # interactive setup: defaults to nvfp4 KV, --kv-resident 32768, elastic GPU vision
notstrata q40             # serve on http://127.0.0.1:23420/v1 (OpenAI-compatible) - video and images on
notstrata migrate --check # after updating: preview config migrations (use --apply for backup-safe upgrades)
notstrata tune --plan     # adaptive per-machine flag tuning plan (--run to benchmark)
notstrata doctor          # any time: runtime, V2 tuning tables, stale shims, config migrations, model state
```

Each model's page has the full instructions:
**[Qwen4-35B-A3B](docs/Q40.md) · [Qwen3.8-Flash-Next](docs/Q38.md) · [Inkling-2-Mini](docs/INK.md)**.

---

*Fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221 (MIT). [License](LICENSE).*
