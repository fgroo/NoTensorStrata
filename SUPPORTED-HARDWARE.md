# Supported hardware

**Validated: exactly one reference configuration** (Linux, below). Every number in the
reference table was measured on it, end-to-end, and is reproducible from this
repository's default posture. Anything not in the table is untested — it may work,
but **you are the test**: build for your card, start the serve once, and read the
`strata: HIP [FALLBACK]:` startup lines (an empty list means no workaround is active).

## The reference configuration (Linux) — measured

| component | validated configuration | measured result |
|---|---|---|
| OS | Arch Linux (CachyOS), ROCm with HIP (or TheRock as a build tree) | — |
| GPU | AMD Radeon RX 6800 16 GB (gfx1030 / RDNA2, no matrix units) | **Qwen4-35B-A3B (q40, DFlash2 drafter, the q4 pack)**: decode **113.3–114.7 tok/s** short-form, 94.7–106.5 at 16K ctx, 81.4–89.9 at 72K ctx; **prefill 2097–2129 tok/s** at 8–32K. The 12-13 release added the RDNA2 kernel batch: **+13.7 % decode** on the IQ4_XS pack, output verified identical |
| GPU link | PCIe 3.0 x16 (Gen4-signalling card at Gen3 link) | 13.9 / 14.2 GB/s measured H2D / D2H |
| CPU | AMD Ryzen 7 5800X3D (Zen 3, 96 MB V-Cache, AVX2) | CPU-pool split-miss compute in place (10 KiB result per missed expert) |
| RAM | 64 GB DDR4 dual-channel | hosts the pinned expert bank |
| Storage | NVMe | PLE n-gram shard streamed, never pinned |
| Quant | GSQ-RCO IQ3_XXS two-shard GGUF + FP8 PLE sidecar (the q4 pack) | 256K default context; `q40-512k` / `q40-1m` presets serve 512 K / 1 M (the 1M posture runs on this box) |
| Quality gate | 30-turn multi-turn agent instrument | 0/30 degenerate turns |

## Qwen3.8-Flash-Next (qwen38fn)

| model | posture | measured result |
|---|---|---|
| qwen38fn (the Flash-Next fine-tune) | RDNA2 reference box, the shipped drafter/pack posture | **~1,000 tok/s prefill, ~50–60 tok/s decode — the owner's reported figures** (live runs; not from the recorded gate battery — treat as owner-reported, unattested) |

## Notes for near neighbors (untested, expected to be close)

| GPU / CPU | status | what was reported |
|---|---|---|
| AMD RX 6700 12 GB (gfx1031) + Ryzen 5 7600 (Zen 4, DDR5) | community report 06.12.2026, unattested (no signed bundle yet) | `notstrata q40` (UD-IQ3_XXS, the 12-06 release): 90–100 tok/s on live thinking text - within the reference box's own live band; per-model attestation (P-v1.1 §13) applies the moment a bundle is filed |

- **RDNA2 notebook cards are identified by exact arch now** (the 12-14 release): RX 6800M /
  6850M / 6700M / 6750M -> gfx1031; RX 6600M / 6650M / 6600S / 6700S / 6800S -> gfx1032;
  RX 7600M / 7600S / 7700S -> gfx1102. A card without a Strata build is refused with a named
  reason (Navi 24; the integrated Radeon 680M / 660M / 610M parts).
- **Other gfx1030 cards** (6800 XT / 6900 XT / 6950 XT, Radeon Pro W6800 / V620): same ISA,
  more VRAM/BW — expected to work; the resident-expert budget scales with free VRAM.
- **gfx1031 / gfx1032**: two supported routes — build for the card's own arch (install the
  matching TheRock `device-gfx1031` / `device-gfx1032` extra), or run a gfx1030 build with
  `HSA_OVERRIDE_GFX_VERSION=10.3.0`. Both discrete SKUs now share the `gfx1030` RDNA2 kernel
  fast paths (`iq_kernels`, `native_mmvq`, `rdna_mmvq`, `verify_kernels`) and 11-flag
  `arch_defaults` preset (`STRATA_GFX103X_DEFAULTS=0` opts out), and the shipped
  `terminal/tools/hip/gfx1031-rocblas-5.8.0.efafc1c1.txt` community table (20 WGPs, `mp=20`)
  loads automatically on matching TheRock `5.8.0.efafc1c1` stacks (newer stacks run rocBLAS defaults
  until you tune per card, docs/WINDOWS.md §5). Compile- and unit-checked across
  `gfx1030;gfx1031;gfx1032`, **unverified on live `gfx1031`/`gfx1032` silicon here**.
  **The verification is yours**: start the serve once and read the `strata: HIP [FALLBACK]:`
  startup lines (empty = no workaround active). Less VRAM: the 12 GB class needs a smaller
  resident set. Reports back are how a card moves from unvalidated to community-validated.
- **RDNA1 (`gfx1012`, experimental compile fallback)**: `fdot2` helpers fall back to scalar FP32
  `fmaf` when `STRATA_HIP_NATIVE_FDOT2` is absent while preserving native `sdot4` (`dp4a`).
  HIP object compilation verified on `gfx1012`; **runtime unverified** on real RDNA1 hardware.
- **RDNA3 (gfx1100+)**: ships WMMA matrix instructions this engine does not use — expected to
  work via the same vector paths, unmeasured.

## Windows (shipped 13.12.2026 — build from source, no installer)

The fork builds from source on Windows against TheRock's nightly ROCm and serves at Linux
parity on the RX 6800 (validated on the reference box). `tools/windows/build-windows.ps1`
automates the TheRock Clang build for the detected card, and
`terminal/tools/windows/enable-large-pages.ps1` grants 2 MiB `SeLockMemoryPrivilege` via UAC
without requiring `lanmanserver` (both updated statically after 12.13.; not re-run on a live Windows
PC after the latest edits). The RDNA2 notebook support and the two gfx1031/gfx1032 routes apply
there too. The setup script itself is Linux-only, and the Terminal's runtime manager does not run
on Windows yet — see docs/WINDOWS.md for the exact flow and its limits.

## Known-not-working / refused

- VRAM classes below 12 GB: the resident-expert budget collapses (Navi 24 / RX 6300-6500 class
  is refused by name at setup and at build time).
- Integrated Radeons (680M / 660M / 610M): refused by name — a discrete card is required
  (Strix Halo gfx1151 remains the supported APU exception).
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`-style unified-memory hacks: implicated in deterministic
  misgeneration on AMD hybrid MoE models.

## Response protocol for new hardware reports

Change **one** variable at a time, keep everything else frozen, same idle box, and score any
output-adjacent change with the instrument before believing it. Bitwise parity or the change
does not land. Attach the `strata: HIP stack:` / `strata: HIP [FALLBACK]:` startup lines and the
`tools/hw/hwprobe.sh` attestation bundle with the report.
