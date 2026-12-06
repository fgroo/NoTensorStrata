# Supported hardware

**Validated today: exactly one configuration.** Every number below was
measured on it, end-to-end, and is reproducible from this repository's
default posture. Anything not in the table is untested — it may work, but
you are the test.

| component | validated configuration | measured result |
|---|---|---|
| OS | Arch Linux (CachyOS), ROCm with HIP | — |
| GPU | AMD Radeon RX 6800 16 GB (gfx1030 / RDNA2, no matrix units) | decode **46–50 tok/s** (engine decode counters; 3.40–3.44 tokens/window at 68.4–74.2 ms), **prefill 224.5 tok/s**, MTP acceptance **55 %** |
| GPU link | PCIe 3.0 x16 (Gen4-signalling card at Gen3 link) | 13.9 / 14.2 GB/s measured H2D / D2H |
| CPU | AMD Ryzen 7 5800X3D (Zen 3, 96 MB V-Cache, AVX2) | CPU-pool split-miss compute in place (10 KiB result per missed expert) |
| RAM | 64 GB DDR4 dual-channel | hosts the full 40 GB pinned expert bank |
| Storage | NVMe | PLE n-gram shard streamed, never pinned |
| Quant | GSQ-RCO IQ3_XXS two-shard GGUF + FP8 PLE sidecar | 122,880-token context |
| Quality gate | 30-turn multi-turn agent instrument | 0/30 degenerate turns (pre-optimization stack; see paper §Limitations) |

## Notes for near neighbors (untested, expected to be close)

| GPU / CPU | status | what the owner reported |
|---|---|---|
| AMD RX 6700 12 GB (gfx1031) + Ryzen 5 7600 (Zen 4, DDR5) | community report 06.12.2026, unattested (no signed bundle yet) | `notstrata q40` (UD-IQ3_XXS, the 12-06 release): 90-100 tok/s on live thinking text - within the reference box's own live band; per-model attestation (P-v1.1 §13) applies the moment a bundle is filed |

- **Other gfx1030 cards** (6800 XT / 6900 XT / 6950 XT, Radeon Pro W6800 /
  V620): same ISA, more VRAM/BW — expected to work; the resident-expert
  budget scales with free VRAM.
- **gfx1031/1032/1034** (RX 6700/6600 series): need
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` and have less VRAM; 12 GB class will
  need a smaller resident set.
- **RDNA3 (gfx1100+)**: ships WMMA matrix instructions this engine does not
  use — expected to work via the same vector paths, unmeasured.

## Known-not-working / refused

- VRAM classes below 12 GB: the resident-expert budget collapses.
- Windows: never attempted (ROCm HIP on RDNA2 consumer is Linux-only here).
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`-style unified-memory hacks: implicated
  in deterministic misgeneration on AMD hybrid MoE models.

## Response-protocol for new hardware reports

Change **one** variable at a time, keep everything else frozen, same idle
box, and score any output-adjacent change with the instrument before
believing it. Bitwise parity or the change does not land.
