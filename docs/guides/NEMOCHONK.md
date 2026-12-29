# NemoChonk-Nano 95B-A7B (`nemochonk`)

Served through the standalone HIP runtime (`strata-nemochonk`), supporting both the native **Ultra
MXFP4 `.strata` pack** (with DMTP-5 drafting and CPU vision encoder) and **native GSQ-RCO GGUF**
(`IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` — all 10 quant codecs verified 20/20 CPU+GPU parity).

Verified on one RX 6800 16 GB (Ryzen 7 5800X3D, hermetic TheRock `10.4.0`, official `temperature=1.0, top_p=1.0, min_p=0.005` sampling; greedy noted where measured):

| format / posture | platform | prefill tok/s | decode tok/s (sampled) | VRAM | notes |
|---|---|---|---|---|---|
| **`Ultra-trunk-MX` `.strata`** (`--config MX` trunk + DMTP-5, `reused=0`, `512` tok) | Linux (`lib=4fa9e3aad700c2a0`) | **770.9** (4K cold) · **965.7** (16K cold, `7.16 GiB/s` PCIe) | **64.7** (4K) · **62.8** (16K) off *(128-tok: `53.2 / 50.8` off, `63.0` greedy)* | `13.31–13.98 GiB` | `R2_SDOT4=3` + `RDNA2_HHS=1`; lookup `56/87` (`4K`), `78/98` (`16K`); `32K` cold `907.9 PP` *(repeated-section lookup `380/383` excluded from dec)* |
| **`Ultra-trunk-MX` + DMTP-5** (`RDNA2_HHS=1`, `R2_SDOT4=3`, `42 GiB` pinned) | Windows 11 | **909.7** (4K cold) · **946.6** (16K cold) | **37.0** (4K) · **40.0** (16K) | `13.32 GiB` | `lib=b0762f57bc844fff`, `0.21 GiB` pageable, `0` `error 719` |
| **GSQ-RCO `IQ3_XXS` + MX-prior** (DMTP-5) | Linux (`lib=4fa9e3aad700c2a0`) | **781.8** (4K) · **1,098.4** (16K) | **44.0** (4K) · **50.9** (16K) | `14.0–14.2 GiB` | `[nemochonk] gguf cpu lane: armed` (AVX2 QAct) |
| **`Ultra` MXFP4 `.strata`** (stock ref, DMTP-5 + Vision) | Linux | **~1,000** (`989 / 1,055`, 16.3K) | **~41.3** (`40.7–41.7`) | `14.37 GiB` | tuned reference (`lib=4fa9e3aad700c2a0`) |

## Repacking the fixed trunk (`Ultra-trunk-MX`)

To shrink the GPU-resident Section 1 fixed trunk of an existing `.strata` v3.1 pack (`Ultra` or `Compact`) from `S8_K` (`4.33 GiB`) down to `MXFP4` (`2.36 GiB`, freeing `~2 GiB` of VRAM for hot routed experts), run [repack_nemochonk_trunk.py](../../models/nemochonk/runtime/tools/repack_nemochonk_trunk.py):

```sh
python3 models/nemochonk/runtime/tools/repack_nemochonk_trunk.py \
  --src NemoChonk-Nano-95B-A7B-Ultra.strata \
  --out NemoChonk-Nano-95B-A7B-Ultra-trunk-MX.strata \
  --config MX
```

- **Configs:** `A` (`S4_K` GDP + FFN, keep `lm_head` + DSA at `S8_K`), `B` (`S4_K` all fixed trunk), `C` (`S3_K` all fixed trunk), **`MX`** (`MXFP4` all fixed trunk, no FWHT — recommended for 16 GiB cards).
- **Zero double-quant (optional):** pass `--orig-dir /path/to/bf16-safetensors` to quantize directly from the original BF16 shards instead of decoding `S8_K`.
- **Preserved verbatim:** Sections 2–5 (routing priors, expert directory, routed expert slabs, golden vectors) and `tok_embeddings.weight` are copied untouched.
- **Scope note:** `repack_nemochonk_trunk.py` repacks `.strata` Section 1 trunks only; GGUF-to-`.strata` conversion and Section 4 routed-expert relayout are not yet automated by a standalone script.

## GGUF sidecars & drafting note

- **GGUF routing prior & DMTP-5 sidecars:** GGUF files do not embed Section 2 routing priors or `draft32k_ids_i32`. When running a GGUF trunk, you can supply external sidecars via:
  - `STRATA_NEMOCHONK_PRIOR_FILE=/path/to/ultra_prior_14336.f32` — seeds hot VRAM expert slots by routing prior.
  - `STRATA_NEMOCHONK_DRAFT32K_IDS_FILE=/path/to/ultra_draft32k_ids.i32` — enables `--dmtp5` proxy head on GGUF trunks (without it, `notstrata` and `windows_configs.py` omit `--dmtp5` and default to `--spec 0`).
- **Production sampled speculation (`--serve`):** Lossless point-mass rejection sampling (`SpecSampleCfg`) runs `DMTP-5` + `SuffixDrafter` at `temperature > 0` (including official `temperature=1.0, top_p=1.0, min_p=0.005`) with mathematically identical target distribution.
- **CPU AVX-512 VNNI+VBMI tier** (`STRATA_NEMOCHONK_GGUF_CPU_AVX2` sibling path) is compile- and logic-verified only —
  the reference box has no AVX-512.

## Runtime knobs

Legacy `NCX_*` aliases remain accepted for one release via `runtime/flag_aliases.json`.

- `STRATA_NEMOCHONK_KV_TYPE` (legacy `NCX_KV_TYPE`) — KV cache format (`q8_0` default, `q4_0`, `bf16`; also `--kv` on `notstrata`)
- `STRATA_NEMOCHONK_RDNA2_HHS=1` (legacy `NCX_RDNA2_HHS`) — enable the 32-row V2 `rocBLAS` HHS prefill table
- `STRATA_NEMOCHONK_GGUF_SDOT4=1` (legacy `NCX_GGUF_SDOT4`) — grouped RDNA2 `sdot4` K-major GGUF expert prefill (default ON; `0` disables)
- `STRATA_NEMOCHONK_GGUF_Q8=1` (legacy `NCX_GGUF_Q8`) — `q8_1+dp4a` GGUF expert decode path (default ON; `0` = naive lane-dot)
- `STRATA_NEMOCHONK_GGUF_CPU_AVX2=1` (legacy `NCX_GGUF_CPU_AVX2`) — AVX2 QAct CPU expert lane (default ON; startup logs `armed` or `scalar-fallback`)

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
