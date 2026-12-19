# Supported hardware

**Four tested PC setups are documented below** — one dual-boot reference machine verified on the
current hermetic TheRock `10.4.0` build (Linux + Windows 11), plus three community/issue setups
tested on **older builds** (noted explicitly in each row). Anything outside these setups is untested —
it may work, but **you are the test**: start the serve once and check `strata: HIP [FALLBACK]:`
(an empty list means no workaround is active).

## Tested PC setups (4 total)

| # | Setup | Build tested | Key results |
|---|---|---|---|
| 1 | **AMD Radeon RX 6800 16 GB (`gfx1030`)**, Ryzen 7 5800X3D, 64 GB DDR4, PCIe 3.0 x16 — **Linux (Arch/CachyOS) & Windows 11 dual-boot** *(reference box)* | **Current** — hermetic TheRock `10.4.0` (`7202007ee`), `rocBLAS 5.10.0` V2 tables | **Linux (`SH_STREAM=1`):** Qwen4 `q4_lite` (`nvfp4`, `--kv-resident 32768`, `dflash2`) **119.6 / 108.3 tok/s** warm TG, **1,728–1,950 tok/s** PF (2K/8K); Flash-Next `ud31` **52.3–52.7 tok/s** TG, **747–842 tok/s** PF; Inkling-2-Mini `ink-fast` **64.9–65.0 tok/s** short / **57.7–58.6 tok/s** 2K–8K TG, **1,112–1,149 tok/s** PF. **Windows (`SH_STREAM=0`):** Qwen4 `q4_lite` **136.4 / 124.6 tok/s** TG, **1,952–1,955 tok/s** 8K PF; Flash-Next **60.0–62.3 tok/s** TG; Inkling `ink-fast` **75.3 / 64.3 tok/s** TG. |
| 2 | **AMD Radeon RX 6900 XT 16 GB (`gfx1030`)**, Ryzen 7 5800X, 78 GB RAM — **Ubuntu 24.04 Docker** ([issue #2](https://github.com/fgroo/NoTensorStrata/issues/2)) | **Older build** — commit `6f6f66e` (ROCm `7.2.4` container, pre-TheRock `10.4.0`) | Qwen4 `q40` `gsq3xxs`, `--kv int8`, `ctx 131072`, `--kv-resident 32768`, DFlash2: **1,768–2,350 tok/s** PF (2K–128K), **104.7 tok/s** long text / **192 tok/s** JSON decode, 3/3 128K needles, 21/21 vision (0.6–0.8 s TTFT). *(Note: the `shed_free_mib: 0` bug reported there is fixed in current builds.)* |
| 3 | **AMD Radeon RX 6800M 12 GB (`gfx1031`)**, Ryzen 9 5980HX, 32 GB DDR4-3600 — **ASUS ROG Strix G513QY, Windows** ([issue #1](https://github.com/fgroo/NoTensorStrata/issues/1)) | **Older build** — initial Windows build (pre-TheRock `10.4.0` / pre-`SH_STREAM=0` default) | Qwen4 `q40` `gsq3xxs`, `262144` ctx, `--kv nvfp4 --kv-resident 20480`, `--spec 3`: **~1,122 tok/s** PF, **91.7 tok/s** decode. *(Community note: reporter also tested a sibling fork at ~1,345 PF / ~106 TG; not re-measured on TheRock `10.4.0` yet.)* |
| 4 | **AMD Radeon RX 6700 (XT) 12 GB (`gfx1031`)**, Ryzen 5 7600 (Zen 4, DDR5), 32 GB RAM — **community report** | **Older build** — `12-06` release (unattested, pre-TheRock `10.4.0`) | `notstrata q40` (`UD-IQ3_XXS`): **90–100 tok/s** on live thinking text. |

> **Older-build notice:** Rows 2–4 were reported on earlier builds before the hermetic TheRock `10.4.0`
> stack, V2 `rocBLAS 5.10.0` tables, `STRATA_SH_STREAM=0` on Windows, and the Inkling-2-Mini prefill fix.
> Expect numbers to shift when re-tested on current builds.

## Recommended posture (default for Qwen 4)

- **KV cache:** `--kv nvfp4` (recommended default on RDNA1/2/3/CUDA; `fp8` on RDNA4; `--kv fp16` restores the exact cache).
- **RAM KV streaming:** `--kv-resident 32768` (recommended on discrete GPUs with >32K context so more experts fit in VRAM).
- **Vision:** **on by default** via the elastic HIP tower (`1,344 MiB` pad, unloads when idle, CPU fallback); pass `no-vision` to turn it off for one start.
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

- **6-arch hermetic TheRock `10.4.0` builds (`gfx1010..1012;gfx1030..1032`):** Prebuilt Linux and Windows
  runtime bundles include fatbins and `.kpack` kernels for all six RDNA1+2 targets natively — no
  `rocm-7.2.4` fallback or `HSA_OVERRIDE_GFX_VERSION=10.3.0` is needed. Only **`gfx1030` (RX 6800)** is
  silicon-verified on TheRock `10.4.0`; `gfx1010`, `gfx1011`, `gfx1012`, `gfx1031`, and `gfx1032` are
  compile- & fatbin-verified only.
- **RDNA2 notebook & desktop IDs:** RX 6800M / 6850M / 6700M / 6750M / 6700 (XT) -> `gfx1031`;
  RX 6600M / 6650M / 6600S / 6700S / 6800S / 6600 (XT) -> `gfx1032`; RX 7600M / 7600S / 7700S -> `gfx1102`.
  Cards without a build target are refused with a named reason (Navi 24; integrated Radeon 680M / 660M / 610M).
- **Other `gfx1030` cards** (6800 XT / 6900 XT / 6950 XT, Radeon Pro W6800 / V620): same ISA, more VRAM/BW;
  resident-expert slots scale with free VRAM. Use `./tune_rocblas` to calibrate a V2 table for your CU/WGP count.
- **RDNA1 (`gfx1010`, `gfx1011`, `gfx1012`):** `gfx1011`/`gfx1012` enable native `sdot4`/`fdot2` (`gfx1010`
  excludes `fdot2` and uses scalar FP32 fallback). Compile- & fatbin-verified only; **runtime unverified**.
- **RDNA3 (`gfx1100+`):** ships WMMA matrix instructions this engine does not use — expected to work via
  vector paths, unmeasured.
- **Linux prebuilt caveat:** Built on a `glibc 2.44` (Arch/CachyOS rolling) toolchain; older distros such as
  Ubuntu 22.04/24.04 may need a source build or older-glibc container.

## Known-not-working / refused

- VRAM classes below 12 GB: the resident-expert budget collapses (Navi 24 / RX 6300-6500 class is refused by name at setup and at build time).
- Integrated Radeons (680M / 660M / 610M): refused by name — a discrete card is required (Strix Halo `gfx1151` remains the supported APU exception).
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`-style unified-memory hacks: implicated in deterministic misgeneration on AMD hybrid MoE models.

## Response protocol for new hardware reports

Change **one** variable at a time, keep everything else frozen, same idle box, and score any
output-adjacent change with the instrument before believing it. Attach the `strata: HIP stack:` /
`strata: HIP [FALLBACK]:` startup lines, the `notstrata doctor` output, and (when available) the
`diagnostics_bundle.py` / `tools/hw/hwprobe.sh` report.
