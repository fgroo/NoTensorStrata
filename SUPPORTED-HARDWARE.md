# Supported hardware

**Four tested PC setups are documented below** — one dual-boot reference machine verified on the
current hermetic TheRock `10.4.0` build (Linux + Windows 11), plus three community/issue setups.
Anything outside these setups is untested — it may work, but **you are the test**: start the serve once
and check `strata: HIP [FALLBACK]:` / `notstrata doctor`.

| # | Hardware & OS | Build | Measured highlights |
|---|---|---|---|
| 1 | **AMD Radeon RX 6800 16 GB (`gfx1030`)**, Ryzen 7 5800X3D, 64 GB DDR4-3200, PCIe 3.0 x16 — **CachyOS Linux & Windows 11 (reference box)** | **Current (`release-20261230`, benches from `release-20261229` on unchanged `shell5-v3`)** — hermetic TheRock `10.4.0` (`rocBLAS 5.10.0.cd3e9b12c61-dirty`, 6-arch Linux & Windows) | **Linux (512-tok official sampling, `lib=4fa9e3aad700c2a0`):** Qwen4 `GSQ3XXS` **2,242.8–2,373.6** PP / **110.8–127.8** dec (`r=1024`, `--pcie-frac 0`); Q3.8fn `UD-IQ1_S` **926.8–1,133.5** PP / **51.7–52.9** dec (`auto:8192`, `pf=0`); Glimmer `FQ4-hybrid` **287.9–451.3** PP / **21.0–24.8** dec (`IQ2_XXS` **313.8–450.2** / **23.9–27.9**); NemoChonk `Ultra-trunk-MX` **770.9–965.7** PP / **62.8–64.7** dec; Inkling `GSQ-RCO-IQ3_XXS` **396.6–471.3** PP / **42.6–65.0** dec. **Windows 11 (`shell5-v3`, `lib=b0762f57bc844fff`):** Qwen4 `GSQ3XXS` **2,133.5–2,145.8** (3.6K) / **2,490.2–2,504.7** (15.2K warm\*) PP, **134.3–135.7** (3.6K) / **105.7–113.4** (15.2K) dec (`auto:16384`); Q3.8fn `UD-IQ1_S` **1,017.4–1,099.8** PP / **63.0–71.8** dec (`pf=0.3`, `auto:8192`); Glimmer `IQ2_XXS` **319.8–470.2** PP / **21.8–24.1** dec; NemoChonk `Ultra-trunk-MX` **909.7–946.6** PP / **37.0–40.0** dec; Inkling `GSQ-RCO-IQ3_XXS` **433.1–474.3** PP / **45.3–53.3** dec (`--chunk 1024`). |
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
- **Windows 6-arch prebuilt (`gfx1010..1012;gfx1030..1032`):** Embeds native engine code objects and
  TheRock `.kpack` / Tensile libraries for all six discrete RDNA1+2 targets (including **RX 6600 / 6600 XT `gfx1032`**).
- **Silicon validation status:** Only **`gfx1030` (RX 6800)** is silicon-verified on TheRock `10.4.0`.
  `gfx1010`, `gfx1011`, `gfx1012`, `gfx1031`, and `gfx1032` are compile- & fatbin-verified only.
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
- Radeon 610M (`gfx1036`, Raphael/Mendocino iGPU): refused by name. (Strix Halo `gfx1151` remains the supported APU exception.)
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`-style unified-memory hacks: implicated in deterministic misgeneration on AMD hybrid MoE models.

## Response protocol for new hardware reports

Change **one** variable at a time, keep everything else frozen, same idle box, and score any
output-adjacent change with the instrument before believing it. Attach the `strata: HIP stack:` /
`strata: HIP [FALLBACK]:` startup lines, the `notstrata doctor` output, and (when available) the
`diagnostics_bundle.py` / `tools/hw/hwprobe.sh` report.
