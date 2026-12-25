# Muse Glimmer 1.5 30B (`glimmer15`)

Served through the dedicated `strata-glimmer` HIP engine (`notstrata glimmer15` / `notstrata glimmer15-128k`)
with BF16 MMVF default ON (exact greedy parity), DFlash2 speculative decoding, and V2 single-hash `rocBLAS`
HHS prefill tuning.

Verified on one RX 6800 16 GB (hermetic TheRock `10.4.0`, official sampling, `2026-12-24`):

| quant / posture | platform | prefill tok/s | decode tok/s | VRAM | validation |
|---|---|---|---|---|---|
| **`FQ4-hybrid`** (DFlash2, BF16 MMVF ON) | Linux | **463.7** (1.4K) · **315.3** (15.2K) | **59.2** (1.4K) · **22.2** (15.2K) | `14.88 GiB` | 64/64 stdio parity · exact greedy BF16 MMVF parity |
| **`FQ4-hybrid`** (DFlash2) | Windows 11 | — | **59.4** (`tau=5.000`) | `13.91 GiB` | live-verified on RX 6800 |
| **`IQ2_XXS`** (DFlash2) | Linux | — | **23.6** (15K) | `10.93 GiB` | saves `~4 GiB` VRAM vs `FQ4-hybrid` |

## You need

- A ROCm-capable AMD GPU (`16 GiB` VRAM recommended for `FQ4-hybrid`; `12–16 GiB` for `IQ2_XXS`)
- Hermetic TheRock `10.4.0` runtime — `./setup.sh --check` (Linux) / `.\setup.cmd -Check` (Windows) or `notstrata doctor glimmer15`

## Install & run

```sh
notstrata setup glimmer15           # zero questions: writes setup state + recommended posture
notstrata setup glimmer15 --plan    # print the plan, change nothing
notstrata doctor glimmer15          # check binary, model files, V2 rocBLAS table
notstrata glimmer15                 # serve (32K default, DFlash2 ON)
notstrata glimmer15-128k            # serve (128K context preset)
notstrata glimmer15 --no-draft      # start without DFlash2
notstrata glimmer15 --kv q8_0       # override KV format (fp16 | q8_0 | q5_0 | q4_0)
notstrata stop                      # stop the serve
```

Setup state lives in `~/.notensor/glimmer15-setup.json`. Per-quant kernel coverage: [docs/OPTIMIZED-QUANTS.md](OPTIMIZED-QUANTS.md).
