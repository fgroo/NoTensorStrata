<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/lisa-su-portrait-dark.svg">
    <img src="docs/lisa-su-portrait.svg" alt="NoTensorStrata — Lisa Su holding an AMD Radeon 6000 card" width="440">
  </picture>
</p>

<h3 align="center">NoTensorStrata tuned for consumer AMD RDNA1/2 — very fast and fun, but still not very simple.</h3>

**Five models, supported:** [Qwen4 35B A3B](docs/guides/Q40.md) (`q40`),
[Qwen3.8-Flash-Next](docs/guides/Q38.md) (`q38`), [Muse Glimmer 1.5 30B](docs/guides/GLIMMER15.md) (`glimmer15`),
[NemoChonk](docs/guides/NEMOCHONK.md) (`nemochonk`), and [Inkling-2-Mini](docs/guides/INK.md) (`inkling2mini`).
For anything else, clone the [upstream](https://github.com/Niko1221/Strata) — this fork does not carry it.
This fork is MIT like upstream.

## Highlights

On one RX 6800 16 GB + Ryzen 7 5800X3D + 64 GB DDR4 — verified on the hermetic TheRock 10.4.0 stack
(`shell5-v3-pkg`), drafter ON, and each family's official sampling settings (direct engine verify runs
matching launcher presets; all speeds in tok/s):

| model (quant / posture) | prefill tok/s | decode warm tok/s | VRAM | validation |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (`GSQ3XXS` / `UD3.5-IQ3_XXS` / `UD3.5-IQ2_XS`, DFlash2, `nvfp4` KV, `512` tok) | **1,956–2,002** (4K) · **2,337–2,673** (24K) | **140.1–160.2** (4K) · **133.3–134.4** (24K) *(`UD3.5-IQ2_XS` all-VRAM*: `152.9` off / `175.3` greedy)* | `13.8–14.4 GiB` | `sdot4=256` · `85` V2 sols · zero-WMMA `.rad` (`1,267` `4K+32` PP / `103.4` `512+128` DF2) · 20/20 needle ladder |
| **Qwen3.8-Flash-Next** (`UD-IQ1_S` + `Q8_0` engram, MTP, `nvfp4` KV, `512` tok) | **935.6** (4K) · **1,319.3** (24K) *(`auto:8192`, `pf=0`)* | **53.0** (4K) · **57.4** (24K) | `~13.8 GiB` (`2,048 MiB` res) | `L3_LOOKAHEAD=0` · `6,279` slots · `104` V2 sols · Linux keeps `--pcie-frac 0` |
| **Muse Glimmer 1.5 30B** (`Ora-2.5bpw` + DFlash `INT4-Q4_K`, `q4_0` KV, `512` tok) | **432.4** (4K) · **284.4** (24K) | **39.0** (4K) · **25.2** (24K) *(`T=16` greedy: `42.0`)* | `10.52 GiB` | `W8_SDOT4=256` + `BF16_MMVF=1` + `EXPDEC` (`T<=8`) + `IQ2_XS`/`IQ1_M` `T=16` (`0` bdiff, `0` spills) |
| **NemoChonk** (`Ultra-trunk-MX` + DMTP-5, `q8_0` KV, `512` tok) | **1,035.8** (4K) · **1,072.4** (24K) *(`IQ3_XXS` solo: `1,168/1,170`)* | **60.6** (4K) · **83.8** (24K) off *(`IQ3_XXS` solo: `45.2/44.6`)* | `13.3–14.0 GiB` | `R2_SDOT4=3` + `RDNA2_HHS=1` · zero prefix reuse (`reused=0`) |
| **Inkling-2-Mini** (`GSQ-RCO-IQ3_XXS`, auto-DFlash2, `512` tok) | **610.7** (4K) · **510.4** (24K) [`--chunk 1024`] | **50.4** (4K) · **46.0** (24K) off *(`60.5` greedy, `4.51 ms` DF2 draft)* | `~14 GiB` cap | `Q8_G32` + `sdot4` DF2 head (`1.96×` faster draft, `64/64` exact) + `IQ3_XXS` split MoE (`52` V2 rows) |

**Notes:**
- `Qwen3.8-Flash-Next` (`UD-IQ1_S` + `54.4 GB` `Q8_0` engram) ran from NVMe at `READY 44 s` with `0` post-warmup eviction pauses (`no-vision` drops VRAM from `15.84` to `15.25 GiB`, leaving `1,254 MiB` free). `*UD3.5-IQ2_XS` all-VRAM (`10,240/10,240` experts in VRAM, `0` misses) used `--kv nvfp4 --kv-resident 20480 --vram-reserve-mib 768`. Single-hash V2 `rocBLAS` tables (Linux `shell5-v3-pkg` `lib=4fa9e3aad700c2a0`, Windows `shell5-v3` multi-arch `lib=b0762f57bc844fff`; `# tuned-on:` verified via `STRATA-HHS-006`) are active across all 5 families.
- Glimmer **`Ora-2.5bpw`** (`10.52 GiB` total VRAM including `1.74 GiB` BF16-codebook `INT4-Q4_K` DFlash) is now natively accelerated across all its mixed IQ formats (`IQ1_M`, `IQ2_XS`, `IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) with `0` spills and `0.00e+00` bit-exact parity (`--draft-no-adaptive --draft-conf 0.35`).
- **Standalone zero-Python Rust launcher** ([launcher/README.md](launcher/README.md), `cargo build --release`) ships alongside the default `./setup.sh` / `notstrata` entrypoint, and **zero-WMMA `.rad` Radiance quant support** is integrated with multi-depth hermetic TheRock `DT_RPATH` (zero symlinks, zero `/opt/rocm`).

### Windows `shell5-v3` (RX 6800 16 GB, `--vram-reserve-mib 2048`, multi-arch `lib=b0762f57bc844fff`, official sampling, `0` `error 719`)

| model (quant / posture) | prefill tok/s | decode tok/s | notes |
|---|---|---|---|
| **Qwen4-35B-A3B** (`GSQ3XXS`, DFlash2, `nvfp4`, `--ple-io mmap --prefill auto:16384`) | **2,133.5–2,145.8** (3.6K) · **2,490.2–2,504.7** (15.2K warm*) | **134.3–135.7** (3.6K hot) · **105.7–113.4** (15.2K) | `d_hist` pinned async fix (`other` −93%); `*HAGS=2` warm (`HAGS=1` first-touch: `2,380.5` hot) |
| **Qwen3.8-Flash-Next** (`UD-IQ1_S` NVMe, `mtp-q2_0`, `nvfp4`, `--pcie-frac 0.3`, `auto:8192`) | **1,017.4** (6.2K) · **1,099.8** (19.3K) *(`pf=0`: `1,043.1 / 1,112.6`)* | **63.0** (6.2K) · **71.8** (19.3K) | `DEVICE_HITS=1` + `--pcie-frac 0.3` (`−1.61 ms/w` @ `6.2K`); `auto:8192` (`+29%` PP); System-managed pagefile |
| **Muse Glimmer 1.5 30B** (`IQ2_XXS`, DFlash Q4_K, `q4_0`, `9.98 GiB`) | **470.2** (1.7K) · **319.8** (16.9K) | **24.1** (1.7K, `tau=2.79`) · **21.8** (16.9K, `tau=1.07`) | `HAGS=1` clean boot; `FQ4-hybrid` spills past `4K` on `<=16 GiB` desktop |
| **NemoChonk** (`Ultra-trunk-MX`, `DMTP-5`, `RDNA2_HHS=1`, `R2_SDOT4=3`, `42 GiB` pinned) | **909.7** (4K cold) · **946.6** (16K cold) | **37.0** (4K) · **40.0** (16K) | `PAL_SDMA=1`, `WDDM_BUDGET=0`, `0.21 GiB` pageable (`7.03` 16K / `7.39` 4K GiB/s PCIe) |
| **Inkling-2-Mini** (`GSQ-RCO-IQ3_XXS`, auto-DFlash2, `Q8_G32`, `--chunk 1024`) | **474.3** (2.7K) · **433.1–451.0** (10.2K) | **53.3** (2.7K) · **45.3–49.3** (10.2K) | `--chunk 1024` (`+12.3%` PP @ `2K`); `52`-row V2 table loaded (`35` tuned) |

- Multi-arch `gfx1010..1012;gfx1030..1032` Windows build (`7/7` exes incl. `tune_rocblas_v2.exe` & HIP vision) and 5 freshly tuned V2 tables (`os=windows lib=b0762f57bc844fff`) — `notstrata doctor` now includes read-only WDDM / `error 719` diagnostics; full `HAGS=1` vs `2` and A/B history in [docs/guides/WINDOWS.md](docs/guides/WINDOWS.md).
- Qwen4-35B-A3B holds the full scored release gate (20/20 needle ladder to 200K, 4/4 tool calls, `nvfp4` KV). Glimmer `FQ4-hybrid` holds 64/64 stdio parity and exact greedy parity with the new BF16×FP32 MMVF drafter kernel (`−7.8%` draft ms/round, default ON; `STRATA_GLIMMER_BF16_MMVF=0` to disable). Inkling-2-Mini holds 3× bit-exact determinism and 160/160 real-text greedy parity (`q8=0/1` × DFlash2) on both `UD-IQ1_S` and `GSQ-RCO-IQ3_S`. The remaining family rows are measured user-path speed runs.

New in this fork:

- **RDNA2 / RDNA1 kernels** — EXPDEC expert kernels, the IQ1/IQ2 expert family, Wave32 DFlash2 Q4 GEMM, single-pass Glimmer `T<=16` IQ/FQ4 and `BF16×FP32` MMVF kernels (default ON), unified `strata-inkling2mini` RDNA2 deterministic `rocBLAS` HHS + Fast Path A2 MoE (`atomics=not_allowed` + ascending CSR buckets) + padded SWA prefill + 26 split per-quant GGUF MoE decode kernels (`22–40` VGPR, 0 spills) + `Q8_G32` `sdot4_i32` trunk shadow (default ON; `STRATA_INK_RDNA2_TRUNK_Q8=0` to disable) + packed `fdot2_f32` tree attention for Inkling-2-Mini, and the standalone NemoChonk HIP runtime — per-quant coverage: [docs/guides/OPTIMIZED-QUANTS.md](docs/guides/OPTIMIZED-QUANTS.md)
- **Hermetic TheRock 10.4.0 stack (Linux + Windows)** — self-contained RDNA1+2 runtime bundles (`gfx1010..1012;gfx1030..1032`) built from pinned upstream sources + 8 patches (`#01`–`#07`, incl. `#05b`; `DT_RPATH` with `$ORIGIN/rocm/lib` on Linux, side-by-side DLL staging on Windows; no `/opt/rocm` fallback needed), V2 content-addressed `rocBLAS` tuning tables
- **Recommended defaults (`q40`)** — **NVFP4 KV cache** (`--kv nvfp4`), **RAM KV streaming** (`--kv-resident 32768` on discrete GPUs with >32K context), **DFlash2 speculative decoding**, **256K context by default** (`q40-512k` / `q40-1m` presets), and **elastic GPU vision on by default** (`1,344 MiB` HIP pad, CPU fallback; `no-vision` disables it)
- **Video and image input on by default** — temporal pairs (`file://` or base64, no flags; `video=frames` / `no-vision` to change)
- **Adaptive tuning & cleaner upgrades** — interactive `notstrata tune -i` (live ASCII progress, convicted-flag guardrails, quality-gated leaderboard), atomic update status stream (`update_status.py`), templated configs isolated in `~/.notensor/`, and backup-safe config migration (`notstrata migrate --check` / `--apply`)

## Set up

### Linux

```sh
./setup.sh --check        # ROCm/HIP packages - names what is missing, with install hints
./setup.sh --tune-ram     # audit/apply Linux AMDGPU/TTM/VM/THP paging tuning via sudo
notstrata setup all       # hardware-adaptive setup + official sampling/thinking for all 5 models
notstrata setup q40 -i    # interactive setup: nvfp4 KV, --kv-resident 32768, elastic GPU vision
notstrata q40             # serve Qwen4-35B-A3B on http://127.0.0.1:23420/v1
notstrata q38             # serve Qwen3.8-Flash-Next (UD-IQ1_S + engram + MTP)
notstrata glimmer15       # serve Muse Glimmer 1.5 30B (FQ4-hybrid + DFlash2 + BF16 MMVF)
notstrata nemochonk       # serve NemoChonk (Ultra + DMTP-5 + Vision)
notstrata inkling2mini    # serve Inkling-2-Mini (unified strata-inkling2mini + DFlash2; aliases: ink, ink-fast)
notstrata ui              # open local web launcher (aliases: webui, launcher)
notstrata migrate --check # preview config migrations (--apply for backup-safe upgrades)
notstrata tune -i         # interactive per-machine flag autotuner
notstrata doctor          # check runtime, V2 tuning tables, stale shims, migrations, model state
```

### Windows

Native Windows builds and setup use PowerShell (`setup.cmd` / `setup.ps1`) and the pinned Windows TheRock 10.4.0 bundle — full guide in [docs/guides/WINDOWS.md](docs/guides/WINDOWS.md):

```powershell
# No compiler needed: install from a prebuilt Windows RDNA1+2 release artifact zip
.\setup.cmd -PrebuiltZip strata-windows-rdna12-prebuilt-<ver>.zip -EnableLargePages -Models D:\Models

# Or build from source & run hardware-adaptive setup for all detected models
.\setup.cmd -Interactive -EnableLargePages -Models D:\Models
.\setup.cmd -Check                  # environment pre-flight (MSVC, LongPathsEnabled, large pages, TheRock)
.\notstrata.cmd q40 -Admin          # serve elevated (2 MiB large pages) — q40|q38|glimmer15|nemochonk|inkling2mini
.\notstrata.cmd emit-configs -Models D:\Models
.\terminal\tools\windows\build-windows.ps1 -Profile all
.\terminal\tools\windows\package-artifacts.ps1 -Tag <ver>   # create deduplicated prebuilt release zip
```

`notstrata setup <model> -i` asks where model files live, online/offline, quant selection, drafter, vision, and one confirmation of recommended memory settings, then verifies pinned downloads by SHA-256 and writes the config. Leave `-i` off for zero-question manifest defaults; `notstrata doctor <model>` reports what is on disk and what is missing.

Model guides:
**[Qwen4-35B-A3B](docs/guides/Q40.md) · [Qwen3.8-Flash-Next](docs/guides/Q38.md) · [Muse Glimmer 1.5 30B](docs/guides/GLIMMER15.md) · [NemoChonk](docs/guides/NEMOCHONK.md) · [Inkling-2-Mini](docs/guides/INK.md) · [Windows](docs/guides/WINDOWS.md)**.

---

*Fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221 (MIT). [License](LICENSE).*
