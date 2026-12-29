# Inkling-2-Mini (`inkling2mini`)

Served through the **unified `strata-inkling2mini` engine** (`notstrata inkling2mini`; aliases: `ink`, `ink-fast`), reading native GGUF files directly with RDNA2 `rocBLAS` HHS prefill, Fast Path A2 MoE, 26 split per-quant GGUF MoE decode kernels (`22–40` VGPR, 0 spills), a `Q8_G32` `sdot4_i32` trunk shadow (default ON), and DFlash2 speculative decoding.

Verified on one RX 6800 16 GB (NVMe, `~14 GiB` VRAM cap, hermetic TheRock `10.4.0` `shell5-v3`):

| quant / platform | prefill | plain decode | real-text DFlash2 (acc) | validation |
|---|---|---|---|---|
| **`GSQ-RCO-IQ3_XXS`** (Linux `--serve` chat, `reused=0`, `512` tok, `lib=4fa9e3aad700c2a0`) | **471.3** (4.0K) · **438.9** (11.7K) · **396.6** (23.9K) | **51.1** (2K) · **48.4** (8K) | **65.0** (4.0K) · **45.5** (11.7K) · **42.6** (23.9K) off | `54–76%` acc (`368/486`, `253/465`, `251/433`), `Q8_G32` + auto-`dflash2.safetensors` *(128-tok chat: `47.2/48.1` off, `51.7/48.0` greedy)* |
| **`GSQ-RCO-IQ3_XXS`** (Linux `--bench` synthetic `% 1000`, `lib=4fa9e3aad700c2a0`) | `630.4` (2K) · `543.4` (8K) | `49.9` (2K) · `47.2` (8K) | — | `ink_main.cpp:184` repeats IDs `100..1099` (`+21–33%` higher PP than real docs) |
| **`GSQ-RCO-IQ3_XXS`** (Windows 11 `--serve`, `lib=b0762f57bc844fff`, `--chunk 1024`) | **474.3** (2.7K) · **433.1–451.0** (10.2K) | — | **53.3** (2.7K) · **45.3–49.3** (10.2K) off | `52`-row V2 table (`35` tuned), `--draft auto` (`dflash2.safetensors`), official sampling (`temp=1.0, top_p=1.0`), `0` `error 719` |
| **`UD-IQ1_S`** (`7.3 GiB`, Linux 2026-12-24 ref) | **589.6** (2K) · **514.6** (8K) (`3.30×` vs `178.7`) | **52.6** / **49.9** (`+35.2%`) | **65.5** (`96/107`, 89.7%) | 160/160 exact greedy parity (`q8=0/1 × DFlash2`) |
| **`GSQ-RCO-IQ3_S`** (`10.64 GiB`, Linux 2026-12-24 ref) | **599.9** (2K) · **513.8** (8K) | **49.3** / **46.3** (`+29.4%`) | **62.6** (`104/117`, 88.9%) | 3× bit-exact determinism · 160/160 exact parity (`q8=0/1 × DFlash2`) |

*Baseline `strata-inkling2mini` on `UD-IQ1_S`: `178.7` / `169.2` prefill, `38.9` / `37.4` decode. Per-quant kernel coverage: [docs/OPTIMIZED-QUANTS.md](OPTIMIZED-QUANTS.md). Legacy separate `ink-fast` Strata-Pack builds are superseded by unified `strata-inkling2mini`.*

## RDNA2 runtime knobs

All optimizations are **default ON** on `gfx1030` with strict determinism (`rocblas_set_atomics_mode(0)` + lock-free ascending `k_moe_build_buckets` in Fast Path A2):

- `STRATA_INK_RDNA2_TRUNK_Q8=0` — disable the `653 MiB` `Q8_G32` `sdot4_i32` trunk shadow (automatically skipped if `< 1 GiB` VRAM headroom remains)
- `STRATA_INK_ROCBLAS=0` — disable the V2 multi-hash `rocBLAS` HHS prefill table (`52` rows, `2.065×`)

## You need

- A ROCm-capable AMD GPU (`14–16 GiB` VRAM recommended for all-resident `UD-IQ1_S` / `GSQ-RCO-IQ3_S` + `Q8_G32` trunk + DFlash2)
- Disk: GGUF quants (~`7.3–23 GB`); `notstrata setup ink` records the pinned lineup and SHA-256 verification
- ROCm/HIP installed — `./setup.sh --check` or `notstrata doctor` names anything missing

## Install & run

```sh
notstrata setup inkling2mini         # writes setup state (pins, 32K context) - zero questions
notstrata setup inkling2mini --plan  # print what it would record, change nothing
notstrata doctor inkling2mini        # what is on disk and what is missing
notstrata inkling2mini               # serve Inkling-2-Mini (aliases: ink, ink-fast)
notstrata stop              # stop the serve
```

No Strata-Pack conversion is required — `strata-inkling2mini` loads native GGUF files directly (bring-up diagnostic: `inkling2mini_walk`). Setup state lives in `~/.notensor/inkling2mini-setup.json` (legacy `ink-setup.json` fallback kept).
