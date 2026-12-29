# Which model runs on which hardware

This fork (NoTensorStrata) supports **five models** on consumer AMD RDNA1+2 discrete GPUs (Linux and Windows, hermetic TheRock 10.4.0 stack, tuned on `gfx1030` RX 6800 16 GB). Upstream's multi-vendor packaging matrix (NVIDIA CUDA, Apple Metal, Intel Arc, Docker) is not carried here — see [upstream Strata](https://github.com/Niko1221/Strata) for it.

Engines are built for RDNA1+2 (`gfx1010..1012;gfx1030..1032`); silicon-verified numbers come from the RX 6800 reference box (other RDNA1+2 targets are compile-/fatbin-verified). See [AMD_HIP.md](../arch/AMD_HIP.md) and [WINDOWS.md](WINDOWS.md).

| Model | Engine Binary | Reference Hardware | Context Presets | Notes |
| --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B](Q40.md) (`q40`) | `strata-qwen4` | RX 6800 16 GB (Ryzen 7 5800X3D, 64 GB DDR4), Linux + Windows | `256K` default; `512K` / `1M` | `GSQ3XXS`, `nvfp4` KV, `--kv-resident 32768`, DFlash2, elastic GPU vision; full scored release gate |
| [Qwen3.8-Flash-Next](Q38.md) (`q38`) | `strata-qwen38fn` | Same reference box, Linux + Windows | `140K` posture | `UD-IQ1_S` + `Q8_0` engram + MTP |
| [Muse Glimmer 1.5 30B](GLIMMER15.md) (`glimmer15`) | `strata-glimmer15` | Same reference box, Linux + Windows | `128K` preset | `FQ4-hybrid` (or `IQ2_XXS`), DFlash2, BF16 MMVF ON |
| [NemoChonk-Nano 95B-A7B](NEMOCHONK.md) (`nemochonk`) | `strata-nemochonk` | Same reference box, Linux + Windows | `128K` / `512K` / `1M` | `Ultra` baseline + DMTP-5 + CPU Vision; experimental `nemochonk-trunk-mx` and `nemochonk-iq3xxs-mx-prior` presets (unscored, diverge from stock) |
| [Inkling-2-Mini](INK.md) (`ink`) | `strata-inkling2mini` | Same reference box, Linux + Windows | Per model guide | Unified `ink` + `ink-fast` binary, `UD-IQ1_S` / `GSQ-RCO-IQ3_S`, DFlash2, `Q8_G32` trunk shadow |

Notes:

- **Measured numbers** and exact validation status live in [README.md](../../README.md) and each model guide linked above.
- **Vision**: image and video input are enabled by default where supported (`q40`/`q38` elastic GPU vision with CPU fallback; `nemochonk` CPU Vision pack; `no-vision` disables it).
- **Other platforms / vendors**: clone [upstream Strata](https://github.com/Niko1221/Strata).
