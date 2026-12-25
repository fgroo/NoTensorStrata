# Supported hardware

**Four tested PC setups are documented below** — one dual-boot reference machine verified on the
current hermetic TheRock `10.4.0` build (Linux + Windows 11), plus three community/issue setups.
Anything outside these setups is untested — it may work, but **you are the test**: start the serve once
and check `strata: HIP [FALLBACK]:` / `notstrata doctor`.

| # | Hardware & OS | Build | Measured highlights |
|---|---|---|---|
| 1 | **AMD Radeon RX 6800 16 GB (`gfx1030`)**, Ryzen 7 5800X3D, 64 GB DDR4-3200, PCIe 3.0 x16 — **CachyOS Linux & Windows 11 (reference box)** | **Current (`release-20261224`)** — hermetic TheRock `10.4.0` (`rocBLAS 5.10.0.cd3e9b12c61-dirty`, 6-arch Linux / 7-arch Windows) | **Linux:** Qwen4 `GSQ3XXS` **2,335 tok/s** PP (14K–15K), **114–122** dec (`STRATA_VERIFY_DEVICE_HITS=1` + `--pcie-frac 0`, `+6.4..+9.3%` bit-exact dec); Q3.8fn `UD-IQ1_S` **1,085–1,091** PP / **57.9–66.0** dec; Glimmer `FQ4-hybrid` **463.7 / 315.3** PP, **59.2 / 22.2** dec; NemoChonk Ultra **~1,000** PP / **~41.3** dec, GGUF `IQ3_XXS` **854–883** PP / **35–37** sampled (**42.4** greedy); Inkling `IQ1_S` **589.6 / 514.6** PP, **65.5** DFlash2 dec. **Windows 11 (7-arch prebuilt):** Qwen4 `GSQ3XXS` **1,930.8** PP (16.5K) / **84.4** long dec / **145.9** code dec (`--kv int8`: **1,776.2** PP / **96.4** dec at 5.1K); NemoChonk GGUF `IQ3_XXS` **807.4** PP / **27.1–29.7** cold dec (`--spec 0`); Glimmer `FQ4-hybrid` **59.4** dec; Inkling **637.5 / 557.6** PP, **97.4** DFlash2 dec. |
| 2 | **AMD Radeon RX 6900 XT 16 GB (`gfx1030`, 80 CUs, 255 W, 1,075 MHz VRAM, -35 mV)**, Ryzen 7 5800X, 80 GB RAM — **Ubuntu 24.04, kernel 7.0, community report** | **Older build + local patches** (`6f6f66e` + ROCm 10.2) | Qwen4 `GSQ-RCO IQ3_XXS`, `--kv int8`, 128K ctx, DFlash2: **1,912** PP (2K), **3,045** PP (16K), **3,087** PP (32K), **110** text / **172** code dec. *(This release incorporates the reporter's `--pcie-frac 0` + `STRATA_VERIFY_DEVICE_HITS=1`, `--kv int8` `w32-fdot2` prompt attention, 60 s GPU vision unload+settle fix, and Q3.8fn `--conversation-spill-persist`. Remaining `int8` dense prompt GEMMs / PR `#7519` is queued for the next release.)* |
| 3 | **AMD Radeon RX 6800M 12 GB (`gfx1031`)**, Ryzen 9 5980HX, 32 GB DDR4-3600 — **ASUS ROG Strix G513QY, Windows** ([issue #1](https://github.com/fgroo/NoTensorStrata/issues/1)) | **Older build** — pre-TheRock `10.4.0` / pre-`SH_STREAM=0` default | Qwen4 `q40` `gsq3xxs`, `262144` ctx, `--kv nvfp4 --kv-resident 20480`, `--spec 3`: **~1,122 tok/s** PF, **91.7 tok/s** decode. |
| 4 | **AMD Radeon RX 6700 (XT) 12 GB (`gfx1031`)**, Ryzen 5 7600 (Zen 4, DDR5), 32 GB RAM — **community report** | **Older build** — `12-06` release (pre-TheRock `10.4.0`) | `notstrata q40` (`UD-IQ3_XXS`): **90–100 tok/s** on live thinking text. |

> **Older-build notice:** Rows 2–4 were reported on earlier builds before the hermetic TheRock `10.4.0`
> stack, single-hash V2 `rocBLAS 5.10.0` tables, `STRATA_SH_STREAM=0` on Windows, and `STRATA_VERIFY_DEVICE_HITS=1`.
> Expect numbers to shift when re-tested on current builds.

## Recommended posture (default for Qwen 4)

- **KV cache:** `--kv nvfp4` (recommended default on RDNA1/2/3/CUDA; `fp8` on RDNA4; `--kv fp16` restores the exact cache).
- **RAM KV streaming:** `--kv-resident 32768` (recommended on discrete GPUs with >32K context so more experts fit in VRAM).
- **Device-side expert hits:** `STRATA_VERIFY_DEVICE_HITS=1` + `--pcie-frac 0` on discrete 16+ GiB RDNA2 (`q40`).
- **Vision:** **on by default** via the elastic HIP tower (`1,344 MiB` pad; Linux auto-unloads + settles after encode to avoid KFD stalls before long prompts); pass `no-vision` to turn it off for one start.
- **OS `STRATA_SH_STREAM`:** `1` on Linux, `0` on Windows discrete RDNA2.

## Reference box details (Linux + Windows, RX 6800)

| component | validated configuration |
|---|---|
| OS | Arch Linux (CachyOS) & Windows 11, pinned hermetic `ROCm/TheRock 10.4.0` (`7202007ee`, `DT_RPATH` / side-by-side DLLs, zero `/opt/rocm`) |
| GPU | AMD Radeon RX 6800 16 GB (`gfx1030` / RDNA2, no matrix units) |
| GPU link | PCIe 3.0 x16 (Gen4-signalling card at Gen3 link; 13.9 / 14.2 GB/s measured H2D / D2H) |
| CPU | AMD Ryzen 7 5800X3D (Zen 3, 96 MB V-Cache, AVX2) |
| RAM | 64 GB DDR4 dual-channel |
| Storage | NVMe (PLE n-gram shard streamed, never pinned) |
| Quant | GSQ-RCO IQ3_XXS two-shard GGUF + PLE sidecar (`q40` 256K default; `q40-512k` / `q40-1m` presets) |

## Target coverage & notes for near neighbors

- **Linux 6-arch bundle (`gfx1010..1012;gfx1030..1032`):** Prebuilt fatbins and `.kpack` kernels cover all six
  discrete RDNA1+2 targets natively (including **RX 6600 / 6600 XT `gfx1032`**). No `HSA_OVERRIDE_GFX_VERSION=10.3.0`
  is needed.
- **Windows 7-arch prebuilt (`gfx1010..1012;gfx1030..1032;gfx1035`):** Embeds native engine code objects for all
  six discrete RDNA1+2 targets (including **RX 6600 / 6600 XT `gfx1032`**) **plus experimental `gfx1035`**
  (Ryzen 9 6900HX / Radeon 680M / 660M). Note: TheRock's bundled `.kpack` / Tensile libraries ship
  `gfx1010..1032` only — **`gfx1035` is experimental and untested on real silicon** (may require
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` on Windows).
- **Silicon validation status:** Only **`gfx1030` (RX 6800)** is silicon-verified on TheRock `10.4.0`.
  `gfx1010`, `gfx1011`, `gfx1012`, `gfx1031`, `gfx1032`, and `gfx1035` are compile- & fatbin-verified only.
- **RDNA2 notebook & desktop IDs:** RX 6800M / 6850M / 6700M / 6750M / 6700 (XT) -> `gfx1031`;
  RX 6600M / 6650M / 6600S / 6700S / 6800S / 6600 (XT) -> `gfx1032`; RX 7600M / 7600S / 7700S -> `gfx1102`.
- **Other `gfx1030` cards** (6800 XT / 6900 XT / 6950 XT, Radeon Pro W6800 / V620): same ISA, more VRAM/BW;
  resident-expert slots scale with free VRAM. Existing `gfx1030` V2 tables still activate (`mp=` mismatch logs an
  info/warn line only); run `notstrata tune` to recalibrate for your CU/WGP count.
- **RDNA1 (`gfx1010`, `gfx1011`, `gfx1012`):** `gfx1011`/`gfx1012` enable native `sdot4`/`fdot2` (`gfx1010`
  excludes `fdot2` and uses scalar FP32 fallback). Compile- & fatbin-verified only; **runtime unverified**.
- **RDNA3 (`gfx1100+`):** ships WMMA matrix instructions this engine does not use — expected to work via
  vector paths, unmeasured.
- **Linux prebuilt caveat:** Built on a `glibc 2.44` (Arch/CachyOS rolling) toolchain; older distros such as
  Ubuntu 22.04/24.04 may need a source build or older-glibc container.

## Known-not-working / refused

- VRAM classes below 12 GB discrete: the resident-expert budget collapses (Navi 24 `gfx1034` / RX 6300-6500 class is refused by name at setup and build time).
- Radeon 610M (`gfx1036`, Raphael/Mendocino iGPU): refused by name. (Rembrandt `gfx1035` / Ryzen 6900HX is accepted as experimental — see Target coverage above; Strix Halo `gfx1151` remains the supported APU exception.)
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`-style unified-memory hacks: implicated in deterministic misgeneration on AMD hybrid MoE models.

## Response protocol for new hardware reports

Change **one** variable at a time, keep everything else frozen, same idle box, and score any
output-adjacent change with the instrument before believing it. Attach the `strata: HIP stack:` /
`strata: HIP [FALLBACK]:` startup lines, the `notstrata doctor` output, and (when available) the
`diagnostics_bundle.py` / `tools/hw/hwprobe.sh` report.
