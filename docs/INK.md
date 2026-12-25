# Inkling-2-Mini (`ink`)

Served through the **unified `strata-inkling` engine** (`notstrata ink`), reading native GGUF files directly with RDNA2 `rocBLAS` HHS prefill, Fast Path A2 MoE, 26 split per-quant GGUF MoE decode kernels (`22–40` VGPR, 0 spills), a `Q8_G32` `sdot4_i32` trunk shadow (default ON), and DFlash2 speculative decoding.

Verified on one RX 6800 16 GB (NVMe, `~14 GiB` VRAM cap, `2026-12-24`, commits `a635ec7ff` + `188a219a4`):

| quant (size) | prefill 2K / 8K | plain decode 2K / 8K | real-text DFlash2 (acc) | validation |
|---|---|---|---|---|
| **`UD-IQ1_S`** (`7.3 GiB`) | **589.6** / **514.6** tok/s (`3.30×` vs `178.7`) | **52.6** / **49.9** tok/s (`+35.2%` vs `38.9`) | **65.5 tok/s** (`96/107`, 89.7%) | 160/160 exact greedy parity (`q8=0/1 × DFlash2`) |
| **`GSQ-RCO-IQ3_S`** (`10.64 GiB`) | **599.9** / **513.8** tok/s | **49.3** / **46.3** tok/s (`+29.4%` vs `38.1`) | **62.6 tok/s** (`104/117`, 88.9%) | 3× bit-exact determinism · 160/160 exact parity (`q8=0/1 × DFlash2`) |

*Baseline `strata-inkling` on `UD-IQ1_S`: `178.7` / `169.2` prefill, `38.9` / `37.4` decode. Per-quant kernel coverage: [docs/OPTIMIZED-QUANTS.md](OPTIMIZED-QUANTS.md). Legacy separate `ink-fast` Strata-Pack builds are superseded by unified `strata-inkling`.*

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
notstrata setup ink         # writes the model's setup state (pins, 32K context) - zero questions
notstrata setup ink --plan  # print what it would record, change nothing
notstrata doctor ink        # what is on disk and what is missing
notstrata ink               # serve Inkling-2-Mini (unified strata-inkling + DFlash2)
notstrata stop              # stop the serve
```

No Strata-Pack conversion is required — `strata-inkling` loads native GGUF files directly. Setup state lives in `~/.notensor/ink-setup.json`.
