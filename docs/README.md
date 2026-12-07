# NoTensorStrata — documentation

Three models, supported on AMD RDNA2 (the reference box: RX 6800 16 GB, ROCm/HIP gfx1030). Start with the
[README](../README.md) ("Set up"), then the page for your model:

- **q40 — Qwen4 35B A3B**: [docs/Q40.md](Q40.md)
- **q38 — Qwen3.8 Flash-Next (qwen38fn)**: [docs/Q38.md](Q38.md)
- **ink — Inkling 2 Mini**: [docs/INK.md](INK.md)

Running it:

- [Update the engine or the running serve](UPDATE.md) — the no-strand update sequence
- [Optimized quants](OPTIMIZED-QUANTS.md) — the IQ1 / IQ2 expert kernels and their caveats
- [Host memory](HOST-MEMORY.md) — hugepages and the expert arena

Hardware and contributions:

- [Supported hardware](../SUPPORTED-HARDWARE.md) and the [hardware attestation protocol](HW-ATTESTATION-PROTOCOL.md)
- [AGENTS.md](../AGENTS.md) — the contribution flow and the non-negotiables

Upstream's documentation - every other model and hardware page, the benchmark evidence, the history - lives
upstream: [Niko1221/Strata, docs](https://github.com/Niko1221/Strata/tree/main/docs). This repository ships the
RDNA2 fork's own pages only.
