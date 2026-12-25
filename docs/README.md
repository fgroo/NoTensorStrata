# NoTensorStrata — documentation

Five models, supported on discrete AMD RDNA1/RDNA2 GPUs (reference box: RX 6800 16 GB, ROCm/HIP `gfx1030`,
hermetic TheRock `10.4.0`). Start with the [README](../README.md) ("Set up"), then the page for your model:

- **q40 — Qwen4 35B A3B**: [docs/Q40.md](Q40.md)
- **q38 — Qwen3.8-Flash-Next (`q38fn`)**: [docs/Q38.md](Q38.md)
- **glimmer15 — Muse Glimmer 1.5 30B**: [docs/GLIMMER15.md](GLIMMER15.md)
- **nemochonk — NemoChonk-Nano 95B-A7B**: [docs/NEMOCHONK.md](NEMOCHONK.md)
- **ink — Inkling-2-Mini**: [docs/INK.md](INK.md)

Running it:

- [Windows setup & tuning](WINDOWS.md) — `setup.cmd`, 7-arch prebuilt bundle, large pages, Windows V2 tables
- [Update the engine or the running serve](UPDATE.md) — the no-strand update sequence
- [Optimized quants](OPTIMIZED-QUANTS.md) — per-quant expert kernels and caveats
- [Host memory](HOST-MEMORY.md) — hugepages / large pages and the expert arena

Hardware and contributions:

- [Supported hardware](../SUPPORTED-HARDWARE.md)
- [AGENTS.md](../AGENTS.md) — the contribution flow and non-negotiables

Upstream's documentation — every other model and hardware page, benchmark evidence, and history — lives
upstream: [Niko1221/Strata, docs](https://github.com/Niko1221/Strata/tree/main/docs). This repository ships the
RDNA1/RDNA2 fork's own pages only.
