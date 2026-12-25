<p align="center">
  <img src="docs/lisa-su-portrait.svg" alt="Lisa Su holding an AMD Radeon 6000 card" width="440">
</p>

<h3 align="center">Strata tuned for consumer AMD RDNA2 — very fast and fun, but still not very simple.</h3>

**Five models, supported:** [Qwen4 35B A3B](docs/Q40.md) (`q40`),
[Qwen3.8-Flash-Next](docs/Q38.md) (`q38`), [Muse Glimmer 1.5 30B](docs/GLIMMER15.md) (`glimmer15`),
[NemoChonk](docs/NEMOCHONK.md) (`nemochonk`), and [Inkling-2-Mini](docs/INK.md) (`ink`).
For anything else, clone the [upstream](https://github.com/Niko1221/Strata) — this fork does not carry it.
This fork is MIT like upstream.

## Highlights

On one RX 6800 16 GB + Ryzen 7 5800X3D + 64 GB DDR4 — measured through the user launcher
(`notstrata <mode>`) with the hermetic TheRock 10.4.0 stack, drafter ON, and each family's official
sampling settings (all speeds in tok/s; see the [host-memory reservation](docs/HOST-MEMORY.md) guide):

| model (quant / posture) | prefill tok/s | decode warm tok/s | VRAM | validation |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (`GSQ3XXS`, DFlash2, `nvfp4` KV) | **2,296** (15.2K) · `1,628 / 2,102 / 2,275` (2K / 7.4K / 43.6K) | **114.0–122.2** (56.5% acc) | `14.16 GiB` | 20/20 needle ladder to 200K · 4/4 tool calls |
| **Qwen3.8-Flash-Next** (`UD-IQ1_S` + `Q8_0` engram, MTP) | **1,085–1,091** (15.2K) · **1,019–1,024** (5.8K) · `439–450` (1.3K) | **57.9–66.0** (`76.4` greedy 1.2K) | `15.84 GiB` (`15.25` `no-vision`) | user-path NVMe run (2026-12-24, `pack/qwen38fn-ud31` + MTP) |
| **Muse Glimmer 1.5 30B** (`FQ4-hybrid`, DFlash2, BF16 MMVF ON) | **463.7** (1.4K) · **315.3** (15.2K) | **59.2** (1.4K) · **22.2** (15.2K) | `14.88 GiB` | 64/64 stdio parity · exact greedy BF16 MMVF parity |
| **NemoChonk** (`Ultra`, DMTP-5 + Vision, HHS tuned) | **~1,000** (`989 / 1,055`, 16.3K) | **~41.3** (`40.7–41.7`) | `14.37 GiB` | tuned Ultra reference; GGUF `IQ3_XXS`: **854–883** PP / **35–37** sampled (**42.4** greedy) |
| **Inkling-2-Mini** (`UD-IQ1_S` / `GSQ-RCO-IQ3_S`, unified `strata-inkling`) | **589.6** (2K) · **514.6** (8K) [`IQ1_S`] · **599.9** (2K) · **513.8** (8K) [`IQ3_S`] | **52.6** plain · **65.5** DFlash2 [`IQ1_S`] · **49.3** plain · **62.6** DFlash2 [`IQ3_S`] | `~14 GiB` cap | **3.30×** prefill · **+35%** decode · 160/160 real-text parity (`q8=0/1` × DFlash2) |

**Notes:**
- `Qwen3.8-Flash-Next` (`UD-IQ1_S` + `54.4 GB` `Q8_0` engram) ran from NVMe at `READY 44 s` with `0` post-warmup eviction pauses (`no-vision` drops VRAM from `15.84` to `15.25 GiB`, leaving `1,254 MiB` free). V2 single-hash `rocBLAS` tables (`lib=76a286461816ba05`, `# tuned-on:` verified via `STRATA-HHS-006`) are now re-tuned and active across all 5 families (including a new 52-row Inkling V2 table); `q38fn` was measured before the hash refresh and retains additional prefill headroom.
- Glimmer also ships an **`IQ2_XXS`** target option (`10.93 GiB` VRAM, `23.6` tok/s at 15K — saves `~4 GiB` VRAM over `FQ4-hybrid`).
- **Windows Pass 2 verified (RX 6800, `--vram-reserve-mib 2048`, 2 MiB large pages, Windows V2 `rocBLAS` tables):** Qwen4 `GSQ3XXS` hit **2,051.3 tok/s** fresh 15.2K PP / **111.8 tok/s** real-text decode and **2,072.5 tok/s** fresh 57.6K PP / **143.8 tok/s** sustained 35.9K-tok decode (`99.1%` expert hit, `69.2%` DFlash2 acc); Inkling-2-Mini beats Linux **+7.2% to +9.9%** (`637.5 / 557.6` PP, `57.8 / 53.5` dec, `97.4 tok/s` DFlash2); Glimmer `FQ4-hybrid` **59.4 tok/s** (`tau=5.000`, `13.91 GiB`); NemoChonk `NCX_RDNA2_HHS=1` loads the 32-row HHS table cleanly; HIP vision/video (`vision_video_smoke.py`) **4/4 PASS** (image `3.95 s` @ `128.4 tok/s`, video `1.42 s` @ `105.3 tok/s`, `strata-vision-hip.exe` `913 MiB`); `q38` NVMe suffix-only baseline (`READY 52.9 s`, `684.4 / 895.8 tok/s` PP at `3.1K / 12.4K`, `36.1–37.4 tok/s` dec, `3,948` slots; `pack/mtp-rt-final` now built + wired for MTP-on); NemoChonk native `GSQ-RCO-IQ3_XXS` (2026-12-25, `--spec 0`, `[ncx] gguf cpu lane: armed`, `NCX_GGUF_SDOT4` + `NCX_GGUF_Q8`): **807.4 tok/s** PP (3.7K) / **27.1–29.7 tok/s** cold dec; **7-arch Windows prebuilt** (`gfx1010..1032` + experimental `gfx1035`) Qwen4 `GSQ3XXS` with `STRATA_VERIFY_DEVICE_HITS=1` + `--pcie-frac 0` + `STRATA_SH_STREAM=0`: **145.9 tok/s** code decode (`88/135` acc) / **1,930.8 tok/s** PP and **84.4 tok/s** dec at 16.5K (`--kv int8`: **1,776.2** PP / **96.4** dec at 5.1K) — full table in [docs/WINDOWS.md](docs/WINDOWS.md).
- Qwen4-35B-A3B holds the full scored release gate (20/20 needle ladder to 200K, 4/4 tool calls, `nvfp4` KV). Glimmer `FQ4-hybrid` holds 64/64 stdio parity and exact greedy parity with the new BF16×FP32 MMVF drafter kernel (`−7.8%` draft ms/round, default ON; `STRATA_GLIMMER_BF16_MMVF=0` to disable). Inkling-2-Mini holds 3× bit-exact determinism and 160/160 real-text greedy parity (`q8=0/1` × DFlash2) on both `UD-IQ1_S` and `GSQ-RCO-IQ3_S`. The remaining family rows are measured user-path speed runs.

New in this fork:

- **RDNA2 / RDNA1 kernels** — EXPDEC expert kernels, the IQ1/IQ2 expert family, Wave32 DFlash2 Q4 GEMM, single-pass Glimmer `T<=16` IQ/FQ4 and `BF16×FP32` MMVF kernels (default ON), unified `strata-inkling` RDNA2 deterministic `rocBLAS` HHS + Fast Path A2 MoE (`atomics=not_allowed` + ascending CSR buckets) + padded SWA prefill + 26 split per-quant GGUF MoE decode kernels (`22–40` VGPR, 0 spills) + `Q8_G32` `sdot4_i32` trunk shadow (default ON; `STRATA_INK_RDNA2_TRUNK_Q8=0` to disable) + packed `fdot2_f32` tree attention for Inkling-2-Mini, and the standalone NemoChonk HIP runtime — per-quant coverage: [docs/OPTIMIZED-QUANTS.md](docs/OPTIMIZED-QUANTS.md)
- **Hermetic TheRock 10.4.0 stack (Linux + Windows)** — self-contained RDNA1+2 runtime bundles (`gfx1010..1012;gfx1030..1032`) built from pinned upstream sources + 4 small build-compat patches (`DT_RPATH` with `$ORIGIN/rocm/lib/llvm/lib` on Linux, side-by-side DLL staging on Windows; no `/opt/rocm` fallback needed), V2 content-addressed `rocBLAS` tuning tables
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
notstrata ink             # serve Inkling-2-Mini (unified strata-inkling + DFlash2)
notstrata migrate --check # preview config migrations (--apply for backup-safe upgrades)
notstrata tune -i         # interactive per-machine flag autotuner
notstrata doctor          # check runtime, V2 tuning tables, stale shims, migrations, model state
```

### Windows

Native Windows builds and setup use PowerShell (`setup.cmd` / `setup.ps1`) and the pinned Windows TheRock 10.4.0 bundle — full guide in [docs/WINDOWS.md](docs/WINDOWS.md):

```powershell
# No compiler needed: install from a prebuilt Windows RDNA1+2 release artifact zip
.\setup.cmd -PrebuiltZip strata-windows-rdna12-prebuilt-<ver>.zip -EnableLargePages -Models D:\Models

# Or build from source & run hardware-adaptive setup for all detected models
.\setup.cmd -Interactive -EnableLargePages -Models D:\Models
.\setup.cmd -Check                  # environment pre-flight (MSVC, LongPathsEnabled, large pages, TheRock)
.\notstrata.cmd q40 -Admin          # serve elevated (2 MiB large pages) — q40|q38|glimmer15|nemochonk|ink
.\notstrata.cmd emit-configs -Models D:\Models
.\terminal\tools\windows\build-windows.ps1 -Profile all
.\terminal\tools\windows\package-artifacts.ps1 -Tag <ver>   # create deduplicated prebuilt release zip
```

`notstrata setup <model> -i` asks where model files live, online/offline, quant selection, drafter, vision, and one confirmation of recommended memory settings, then verifies pinned downloads by SHA-256 and writes the config. Leave `-i` off for zero-question manifest defaults; `notstrata doctor <model>` reports what is on disk and what is missing.

Model guides:
**[Qwen4-35B-A3B](docs/Q40.md) · [Qwen3.8-Flash-Next](docs/Q38.md) · [Muse Glimmer 1.5 30B](docs/GLIMMER15.md) · [NemoChonk](docs/NEMOCHONK.md) · [Inkling-2-Mini](docs/INK.md) · [Windows](docs/WINDOWS.md)**.

---

*Fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221 (MIT). [License](LICENSE).*
