release: release-20261224

Notes: Five-model hermetic TheRock 10.4.0 RDNA1+2 release (`construct-20261225`, source cut `0c50745b5` from fork `35b7b10e4`; dev tip `1d45efa8b`). Self-contained runtime bundles (zero `/opt/rocm`), backup-safe `notstrata migrate --apply`, automatic `notstrata` `PATH` setup on Linux and Windows (opt-out `--no-path` / `-NoPath`), single-hash V2 `rocBLAS 5.10.0` tables re-swept on silicon (`lib=76a286461816ba05` Linux, `lib=1b5926c5e7aaf848` Windows), and `notstrata doctor` pre-flight checks.

Highlights (RX 6800 16 GB, Ryzen 7 5800X3D, hermetic TheRock 10.4.0, official sampling):
- **Qwen4-35B-A3B (`q40`, `GSQ3XXS`, DFlash2, `--kv nvfp4`):** `STRATA_VERIFY_DEVICE_HITS=1` + `--pcie-frac 0` enabled by default on discrete 16+ GiB RDNA2 (**+6.4% to +9.3%** decode, bit-exact). Linux: **2,335 tok/s** PP (14K–15K), **114–122** dec. Windows 7-arch prebuilt: **1,930.8 tok/s** PP (16.5K), **84.4** long dec / **145.9** code dec (`--kv int8`: **1,776.2** PP / **96.4** dec at 5.1K).
- **Qwen3.8-Flash-Next (`q38` / `q38fn`, `UD-IQ1_S` + `Q8_0` engram + MTP):** **1,085–1,091 tok/s** PP (15.2K), **57.9–66.0** dec (NVMe); `--conversation-spill-persist` enabled by default.
- **Muse Glimmer 1.5 30B (`glimmer15`, `FQ4-hybrid` / `IQ2_XXS`, DFlash2, BF16 MMVF ON):** **463.7 / 315.3 tok/s** PP, **59.2 / 22.2** dec (Linux); **59.4** dec (Windows). New guide: `docs/GLIMMER15.md`.
- **NemoChonk-Nano 95B-A7B (`nemochonk`):** Ultra MXFP4 `.strata` **~1,000** PP / **~41.3** dec (DMTP-5 + CPU Vision); native GSQ-RCO GGUF `IQ3_XXS` (all 10 codecs 20/20 parity, `NCX_GGUF_SDOT4` + `NCX_GGUF_Q8` + AVX2 QAct armed): Linux **854–883** PP / **35–37** sampled (**42.4** greedy); Windows **807.4** PP / **27.1–29.7** cold dec (`--spec 0`). Launchers now auto-guard `--dmtp5` off (`--spec 0`) for `.gguf` trunks (`draft32k_ids_i32` is `.strata`-only). New guide: `docs/NEMOCHONK.md`.
- **Inkling-2-Mini (`ink`, unified `strata-inkling`, DFlash2):** Linux **589.6 / 514.6** PP, **65.5** DFlash2 dec (`IQ1_S`); Windows **637.5 / 557.6** PP, **97.4** DFlash2 dec.
- **Bug fixes:** `--kv int8` supported on wave32 `fdot2` prompt attention (`W32KvMode::Int8`, 0 spills, exact greedy parity); Linux elastic GPU vision auto-unloads + settles after encode (resolves 60 s KFD stall before long prompts); `setup.sh` branches `notstrata` vs `notstratadev` on `docs/dev-log/`; `serve/server.py` initializes `sampling_off_defaults` in mock mode; `windows_configs.py` normalizes backslash separators in `_find_first`; non-fork `engine/bench/` files pruned from the source cut with CMake `EXISTS` guards (5/5 CMake configures PASS).
- **Docs refreshed:** `README.md`, `AGENTS.md`, `SUPPORTED-HARDWARE.md`, `docs/README.md`, `docs/GLIMMER15.md`, `docs/NEMOCHONK.md`, and `terminal/tools/windows/README.md`.

Honesty notes:
- Not bit-identical to `release-20261219` (deterministic numbers change accepted by owner; needle ladder 20/20 IDENTICAL to 205K, tool-call 4/4 identical).
- `gfx1035` (Ryzen 9 6900HX / Radeon 680M) code objects are embedded in the Windows 7-arch prebuilt, while TheRock's `.kpack` / Tensile libraries cover `gfx1010..1032`; `gfx1035` stays **experimental** and untested on real silicon.
- NemoChonk GGUF AVX-512 VNNI+VBMI tier is compile- and logic-verified only (no AVX-512 on the reference box).
- Linux prebuilt built on `glibc 2.44` (Arch/CachyOS rolling).

Validation on `0c50745b5`:
- `gate-v2.sh`: **28 pass, 0 fail** (incl. §8b lock pins + §8c 809-file `SHA256SUMS.txt`)
- 5/5 CMake configures PASS (`nemochonk`, `vision_hip`, `glimmer`, `q4_lite`, `flash_next`)
- 5/5 simulated envs PASS: `clean` **4/0**, `container` **5/0**, `upgrade` **8/0**, `config_sim` **12/0**, `deploy_sim` **19/0** (incl. W11 auto-PATH without `--add-path`)
- Linux pytest: **94/94 PASS**

## Assets

- **Linux 6-arch runtime bundle (`gfx1010..1012;gfx1030..1032`):** `strata-linux-rdna12-runtime-93fafc991.tar.zst` — **194 MB (202,774,778 B)**, sha256 `cb0d7b5383b9c01806cdec301a56b246bebdc19abf3321e2e9b61cfc01bcbdc4` (`librocblas.so.5` sha16 `76a286461816ba05`, 809-file `SHA256SUMS.txt`).
- **Windows 7-arch prebuilt bundle (`gfx1010..1012;gfx1030..1032;gfx1035`):** `strata-windows-rdna12-prebuilt-release-20261224.zip` — **341.2 MB (357,745,645 B)**, sha256 `9eeb559f95c6bbafd249e48df0e3b679a4f2f80187e10259257c32b1a7cf231f` (all 7 binaries, 5 Windows V2 tables `lib=1b5926c5e7aaf848`, 13 deduplicated DLLs, 6 `.kpack` files; `gfx1035` experimental).
