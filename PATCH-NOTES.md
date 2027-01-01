release: release-20270101

Notes: Major RDNA2 speedups across all 5 models (Muse Glimmer 1.5 Ora-2.5bpw +51% decode, Inkling-2-Mini +17% at 24K with ~2x faster drafting, faster Qwen4 and NemoChonk), full .rad Radiance model support on RDNA2, portable zero-symlink Linux bundles, updated Windows 6-arch prebuilts + tuning, and an optional zero-Python Rust launcher preview (Linux).

> **Help test other AMD GPUs & Windows setups:** this fork is primarily tested on **Linux + RX 6800**. If you hit an issue on another RDNA1/2 card, RAM/VRAM size, or Windows setup, please open an issue or PR with your GPU, OS/driver, and logs.

### Upgrade steps (from `release-20261230`)
1. `notstrata stop`
2. `git pull --ff-only` (or unpack the release archive)
3. `./setup.sh --check` (Linux) or `.\setup.cmd -Check` (Windows)
4. Install the updated 6-arch prebuilt bundle for your OS *(Linux users: the 502 MiB runtime bundle is unchanged — no need to re-download it).*
5. Run `notstrata doctor --models <dir>`, then start as usual (`notstrata <mode>` or `notstrata ui`).

*(Upgrading from `release-20261224` or older: run `notstrata migrate --check && notstrata migrate --apply` first.)*

### Highlights (RX 6800 16 GB, official sampling, drafter ON)
- **Muse Glimmer 1.5 30B (`Ora-2.5bpw`):** **+51% faster** decode at 4K (`25.8 -> 39.0 tok/s`) and **+17% faster** at 24K (`21.6 -> 25.2 tok/s`), with `432 / 284 tok/s` prefill and bit-exact outputs.
- **Inkling-2-Mini (`GSQ-RCO-IQ3_XXS`):** nearly **2x faster** DFlash2 drafting, lifting 24K decode to **46.0 tok/s** (`+17%`) and 4K decode to **50.4 tok/s** (`611 / 510 tok/s` prefill).
- **Qwen4-35B-A3B:** faster decode across IQ3/IQ4/Q5/Q6 quants (**140–160 tok/s** at 4K, **133–134 tok/s** at 24K; **2,337–2,673 tok/s** 24K prefill), plus **100%-VRAM** expert residency on `UD3.5-IQ2_XS` (`152.9` official / `175.3 tok/s` greedy).
- **Full `.rad` Radiance quant support on RDNA2:** runs Qwen4 `.rad` packs natively on RX 6800 without matrix cores (`103 tok/s` decode, `1,267 tok/s` prefill).
- **NemoChonk (`Ultra-trunk-MX`):** **1,036 / 1,072 tok/s** prefill and **60.6 / 83.8 tok/s** decode (4K / 24K).
- **Cleaner, self-contained Linux & Windows bundles:**
  - Linux engines now find the bundled ROCm/TheRock runtime automatically with **no symlinks** and **no system `/opt/rocm` fallback**.
  - Updated 6-arch Windows prebuilt bundle (`RX 5000 / RX 6000` families) with complete `Qwen3.8-Flash-Next` long-prompt tuning (`+8–9%` on 16K chunks) and stricter Windows install/launch verification.
- **Standalone Rust launcher preview (`launcher/`):** optional zero-dependency, zero-Python launcher and OpenAI/Anthropic HTTP server (`cargo build --release`). The standard `./setup.sh` / `notstrata` launcher remains the default.

### Good to know
- **Non-RX 6800 cards (`RX 6800M`, `RX 6700 XT`, `RX 6600`, `RX 5000`):** all 6 architectures are compiled and included in both prebuilt bundles, but only RX 6800 has been benchmarked on physical hardware by the maintainer.
- **Rust launcher (`launcher/`):** Linux-only for now; Windows continues using `Start-Strata.cmd` / `notstrata.ps1`.
- **Windows tuning tables:** full 5-model coverage for RX 6800 and `q40` for RX 6800M; other RDNA1/2 cards can generate a local table with `tune_rocblas_v2.exe`.

<!-- ASSETS:BEGIN -->
## Assets

- **Linux 6-arch runtime bundle:** `strata-linux-rdna12-runtime-720007ee-shell5-v3-pkg.tar.zst` — **526,697,506 B (502.3 MiB)**, sha256 `5d9c7f8b1bdfd0ad5988cf8c82c2e138c43a5737962a1ed6a908c1c5cb9561eb` (`librocblas` `4fa9e3aad700c2a0`).
- **Linux 6-arch prebuilt bundle:** `strata-linux-rdna12-prebuilt-release-20270101.tar.zst` — **110,018,393 B (104.9 MiB)**, sha256 `b3f296e43bcbbcdb49f027300eae6072ae82ee9d66dfa1e082c22617e3c9a10c`.
- **Windows 6-arch prebuilt bundle:** `strata-windows-rdna12-prebuilt-20270101-5120e99ed.zip` — **420,711,971 B (401.2 MiB)**, sha256 `770a8a33d9c000802d723281524679b3cd4337246410317bb461c1f922c417b0` (from `5120e99ed`, `librocblas` `b0762f57bc844fff`).
- **Checksums:** `SHA256SUMS.txt` (`365 B`).
<!-- ASSETS:END -->
