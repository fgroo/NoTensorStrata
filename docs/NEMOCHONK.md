# NemoChonk-Nano 95B-A7B (`nemochonk`)

Served through the standalone HIP `ncx` runtime (`strata-nemochonk`), supporting both the native **Ultra
MXFP4 `.strata` pack** (with DMTP-5 drafting and CPU vision encoder) and **native GSQ-RCO GGUF**
(`IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` — all 10 quant codecs verified 20/20 CPU+GPU parity).

Verified on one RX 6800 16 GB (Ryzen 7 5800X3D, hermetic TheRock `10.4.0`, `NCX_RDNA2_HHS=1` 32-row V2 table):

| format / posture | platform | prefill tok/s | decode tok/s | VRAM | notes |
|---|---|---|---|---|---|
| **`Ultra` MXFP4 `.strata`** (DMTP-5 + Vision) | Linux | **~1,000** (`989 / 1,055`, 16.3K) | **~41.3** (`40.7–41.7`) | `14.37 GiB` | tuned reference (`lib=76a286461816ba05`) |
| **GSQ-RCO `IQ3_XXS` GGUF** (`--spec 0`, `NCX_GGUF_SDOT4=1`, `NCX_GGUF_Q8=1`) | Linux | **854–883** (16.3K) | **35–37** sampled (**42.4** greedy) | `14.21 GiB` | `[ncx] gguf cpu lane: armed` (AVX2 QAct) |
| **GSQ-RCO `IQ3_XXS` GGUF** (`--spec 0`, 12 CPU threads) | Windows 11 | **807.4** (3.7K) | **27.1–29.7** cold | `14.14–14.21 GiB` | `lib=1b5926c5e7aaf848`, AVX2 QAct armed |

## Current GGUF drafting note

- **DMTP-5 (`--dmtp5`) currently supports `.strata` Ultra packs only.** GGUF trunks do not carry
  `draft32k_ids_i32`, so both the Linux launcher (`terminal/bin/notstrata`) and Windows config generator
  (`windows_configs.py`) automatically omit `--dmtp5` and set `--spec 0` when a `.gguf` trunk is selected
  (with a stderr notice on Linux). External/derived GGUF proxy-head support is planned for the next release.
- **CPU AVX-512 VNNI+VBMI tier** (`NCX_GGUF_CPU_AVX2` sibling path) is compile- and logic-verified only —
  the reference box has no AVX-512.

## Runtime knobs

- `NCX_KV_TYPE` — KV cache format (`q8_0` default, `q4_0`, `bf16`; also `--kv` on `notstrata`)
- `NCX_RDNA2_HHS=1` — enable the 32-row V2 `rocBLAS` HHS prefill table
- `NCX_GGUF_SDOT4=1` — grouped RDNA2 `sdot4` K-major GGUF expert prefill (default ON; `0` disables)
- `NCX_GGUF_Q8=1` — `q8_1+dp4a` GGUF expert decode path (default ON; `0` = naive lane-dot)
- `NCX_GGUF_CPU_AVX2=1` — AVX2 QAct CPU expert lane (default ON; startup logs `armed` or `scalar-fallback`)

## You need

- A ROCm-capable AMD GPU (`16 GiB` VRAM recommended) + `48–64 GB` system RAM for offloaded experts
- Hermetic TheRock `10.4.0` runtime — `./setup.sh --check` (Linux) / `.\setup.cmd -Check` (Windows) or `notstrata doctor nemochonk`

## Install & run

```sh
notstrata setup nemochonk        # zero questions: writes setup state + recommended posture
notstrata doctor nemochonk       # check binary, model files, V2 rocBLAS table
notstrata nemochonk              # serve (128K default)
notstrata nemochonk-512k         # serve (512K context preset)
notstrata nemochonk-1m           # serve (1M context preset)
notstrata nemochonk --no-draft   # disable DMTP-5 on .strata packs
notstrata stop                   # stop the serve
```

Setup state lives in `~/.notensor/nemochonk-setup.json`. Per-quant kernel coverage: [docs/OPTIMIZED-QUANTS.md](OPTIMIZED-QUANTS.md).
