---
name: strata-q4-setup
description: Hardware- and quant-aware setup, tuning, and launch rules for Qwen4-35B-A3B (`notstrata q40` / `notstrata setup`), covering CPU ISA, RDNA2/3/3.5-APU/4 differences, `--vram-reserve-mib`, `--max-context`, `--kv-resident` RAM streaming, and `DFlash2` vs `MTP`.
---

# Strata Qwen4 Setup & Hardware Tuning Guide

Use this skill when setting up, advising on, or tuning `Qwen4-35B-A3B` across different CPUs, GPUs, VRAM/RAM budgets, and quant packs.

## 1. Interactive & Non-Interactive Setup CLI

Run the setup advisor before changing hardware or quant defaults:

```bash
# Inspect hardware, disk packs, VRAM/RAM fit table, and recommendations without writing
notstrata setup --plan

# Inspect a specific quant or context size
notstrata setup --plan --quant iq3_xxs --ctx 262144 --reserve-mib 2048

# Interactive setup (configures --reserve-mib, --max-context, --kv-resident, DFlash2 vs MTP)
notstrata setup

# Non-interactive apply of recommended defaults (writes ~/.notensor/q4-setup.json)
notstrata setup --yes
```

- Implementation: [q4_setup.py](terminal/strata_control/q4_setup.py)
- Launcher integration: [notstrata](terminal/bin/notstrata) reads `~/.notensor/q4-setup.json` automatically in `q40` mode (`NOTENSOR_IGNORE_Q4_SETUP=1` bypasses it without deleting the file).

## 2. Configurable Capacity & Memory-Streaming Knobs

| Knob | Default | Rules & Measured Behavior |
|---|---|---|
| `--vram-reserve-mib` | `2048` | Floor `2048 MiB` on discrete desktop GPUs to prevent KFD / compositor evictions. 06.12.: raised from `1024` - on a card that also drives the desktop, other applications took ~640 MiB of a 1 GiB load-time reserve within an hour, and the engine does not re-read free VRAM after the load. |
| `--max-context` | `262144` (`256K`) | Native Qwen4 context without YaRN (`context_length = 1048576` in GGUF). At `256K` with `--kv fp16` + `--kv-resident 32768`: `~5.00 GiB` host K/V copy + `384 MiB` VRAM idx/RoPE metadata (`~7,908` resident experts, `~27.8 GiB` host RAM free). Presets for `512K` ([strata-qwen4-512k.json](terminal/serve/strata-qwen4-512k.json), `notstrata q40-512k`) and `1M` ([strata-qwen4-1m.json](terminal/serve/strata-qwen4-1m.json), `notstrata q40-1m`) keep native RoPE and switch to `--kv int8` + `--kv-resident 32768` (`~5.16 GiB` host KV at `512K`, `~10.31 GiB` host KV at `1M`). |
| `--kv-resident N` | `32768` (16 GiB discrete) / `0` (UMA or `>=24 GiB` fitting full) | Keeps `N` recent/hot QSA KV tokens in VRAM (`min 4096`) and streams colder overflow QSA blocks to **unpinned** host RAM (`VmPin: 0 kB`, `0` KFD evictions). On RX 6800 (`16 GiB`, `140K` ctx), `32768` frees `~2.04 GiB` VRAM (`+1,762` resident experts: `5,224 -> 6,986`), improving `short5` `101.3 -> 105.5` and `72K` decode `71.8 -> 82.4 tok/s` (`99.2%` expert hit, `92.68%` KV VRAM hit). Avoid small windows (`8192` drops `72K` KV VRAM hit to `85.96%`). Keep `STRATA_KV_HOST_DMA=0` (HIP default direct stores). |
| `--ple-io direct` | `direct` | **Mandatory.** Never load the `~21 GB` `Q8_0` n-gram (`engram`) table into RAM. |

Host RAM sizing checked by `q4_setup.py`:
- Overflow QSA KV at `fp16` (`10` QSA layers, `2` K/V heads, `256` head_dim) uses **`20,480 B/tok`** (`2.67 GiB` at `140K`; half in `fp8`/`int8`), plus engine RSS (`~19 GB` under multi-turn conversation cache); `q4_setup.py` disables host KV streaming automatically when available RAM margin is insufficient.

## 3. Drafter Choice: `DFlash2` vs `MTP`

- **Discrete GPUs & Strix Halo (`cuda` / `hip` non-CDNA)** with both `dflash2-q4-q4.pack` (`~449 MiB`, or `q8` `~577 MiB`) and `mtp-q4-rt/draft_vocab.bin`: **prefer `DFlash2`**.
  - Verified on RX 6800 (`gfx1030`): frees `~1.5–1.6 GiB` VRAM over `mtp-q4-rt` (`~2,131 MiB`), lifting auto resident experts (`~5,223 -> ~7,099`, or `~8,082` combined with `--kv-resident 32768`), beating MTP on all 3 interleaved tests (`short +9.7%`, `16K +5.5%`, `THINK +4.0%`), and passing a `45/45` multi-turn rewind soak with `0` faults/evictions.
  - Required Qwen4 DFlash2 flags (must include `--draft-tap block-input` and `--draft-fallback none`):
    ```
    --draft dflash2 --draft-model <dflash2-q4-q4.pack> --draft-tap block-input --draft-fallback none \
      --mtp-draft-vocab <mtp-q4-rt/draft_vocab.bin> --spec 6 --draft-conf 0.35
    ```
  - Strip `--mtp`, `--spec-min-p` when using `DFlash2`.
- **When to keep `MTP`**: `CDNA`, CPU-only, `OpenCL`/`SYCL` builds without DFlash2 kernel support, or when `DFlash2` pack / `draft_vocab.bin` is absent.

## 4. Hardware Architecture Matrix (What Changes Across Machines)

### CPU ISA (`AVX-512` vs `AVX2`)
- **Full `AVX-512`** (`avx512f`, `avx512bw`, `avx512vl`, `avx512_vnni`, `avx512vbmi`): fastest CPU miss-pool kernels; supports both canonical packs and `native_experts.txt` packs.
- **`AVX2`-only** (e.g., Ryzen 7 5800X3D): canonical packs *without* `native_experts.txt` crash/fail; **must** use packs built with `native_experts.txt` (`pack-iq3_xxs`).

### AMD RDNA & APU Families
| Family / Arch | WMMA | KV Format | `STRATA_SH_STREAM` | DFlash2 `--spec` | Notes |
|---|---|---|---|---|---|
| **RDNA2** (`gfx1030` RX 6800) | No | `fp16` | `1` (enabled) | `6` | Wave32 native (`dflash2.cu` auto-routes `df2_q4_auto` to `rows <= 640 ? 55 : 81` signed-nibble GEMM + `EXPDEC` expert kernels enabled). Needs `STRATA_SPEC_PCUM=1`, `STRATA_SPEC_PCUM_S1=0.20`, and `tools/hip/gfx1030-rocblas-5.8.0-q4lite.txt`. Check glibc arena posture (`MALLOC_MMAP_THRESHOLD_=268435456`) and THP/zone fragmentation (`0` KFD pauses). Verified gate (`b28a656c5`, x3): `~2097–2129 t/s` prefill (`8K–32K`), `113.3–114.7 t/s` short, `94.7–106.5 t/s` `16K`, `81.4–89.9 t/s` `72K`. |
| **RDNA3** (`gfx1100`/`gfx1101`) | Yes | `fp16` | `0` | `6` | Do not force `gfx1030` rocBLAS tables. |
| **RDNA3.5 APU / UMA** (`gfx1151` Strix Halo, `gfx1150`, `gfx1103`) | Yes (RDNA3.5) | `fp16` | `0` | `8` (`gfx1151`) / `6` | **Keep `--kv-resident 0`** (RAM and VRAM are unified memory; streaming KV saves 0 memory and adds copy overhead). |
| **RDNA4** (`gfx1200`/`gfx1201`) | Yes (`STRATA_DFLASH_WMMA=1`) | `fp8` | **`0` (MANDATORY)** | `6` | **`STRATA_SH_STREAM=1` halves decode speed on `gfx12`** (measured regression in `tune_knobs.py`). Enable `--kv fp8`. |
| **CUDA** (`sm_80+`, Blackwell `sm_120`) | Yes | `fp8` (`sm_89+`) / `fp16` | `0` | `8` (`sm_120 >=40G`) / `6` | Prefer full VRAM KV if `>= 24–32 GiB` fits all `10,240` experts comfortably. |

## 5. Qwen4 Quant Status Notes
- **Supported default**: `UD-IQ3_XXS` (`pack-iq3_xxs`: `13.20 GiB` experts, `773 MiB` `dense.bin`, wikitext PPL `5.0986`).
- **GSQ-RCO (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`)**: Smaller routed experts (`11.285 GiB` in `GSQ-RCO IQ3_XXS`, `9.355 GiB` in `GSQ-RCO IQ2_S` vs `13.203 GiB` Unsloth `UD-IQ3_XXS`), larger dense weights (`1.8 GiB` `dense.bin`), higher wikitext PPL (`5.4350` / `5.6086`). All expert quant types used by GSQ-RCO (`IQ1_M` `29`, `IQ1_S` `19`, `IQ2_XXS` `16`, `IQ2_XS` `17`, `IQ2_S` `22`, `IQ3_XXS` `18`, `IQ3_S` `21`, `Q4_K` `12`) now have native GPU expert, MMVQ, and BF16 kernels in `notstrata-dev` and pass kernel/shard parity (`0` failures).
