# Inkling-2-Mini (`ink`)

The third model, served through **two engines — pick a mode per start**:

| launcher | engine | decode | prefill 2K / 8K | VRAM | why |
|---|---|---|---|---|---|
| `notstrata ink` | upstream's Inkling-2 engine (`strata-inkling`) | 38.6 tok/s | 184 / 178 tok/s | 11.2 GiB | quality: top-1 agrees with an fp32 CPU reference 98.3 % of the time (the fork's engine: 86.2 % — it computes in lower precision by design) |
| `notstrata ink-fast` | the fork's Inkling-2 engine | 56.8 tok/s | 545 / 510 tok/s | 12.6 GiB | speed: +47 % decode, ~2.9× prefill over upstream's engine |

**Status, plainly:** the model was retired from the reference box on 2026-12-06 (replaced by
Qwen4-35B-A3B), and the 12-06 cut did **not** gate it — the engine code `ink-fast` runs changed in that
cut untested. The rows above are the last certified evidence (the 12-05 gate, UD-Q2_K_XL, 32K context)
standing for 12-05 code; in the 12-06 tree three of the six prefill-table cells read 18–25 % lower,
reproducibly, under investigation. **No further optimization is scheduled for this model.** The per-cut inkling gate is retired too (the
owner, 07.12.): both engines are still compile-verified by every cut's build, but the serve gate is not
re-run — `INKLING_GATE=1` on the cut brings it back. The kernel
coverage it already has (the six-cell certified table with checksums, the head-to-head against upstream's
engine with its stated handicap): [docs/OPTIMIZED-QUANTS.md](OPTIMIZED-QUANTS.md). Both modes are text
only — the vision reader has no Inkling reader yet.

## You need

- A ROCm-capable AMD GPU; 11–13 GiB VRAM depending on the mode
- Disk: the GGUF quants run ~11–23 GB each; `notstrata setup ink` records the pinned 0.2.23 lineup
  (the Strata packs SQ-20 / SQ-15 / SQ-10, GSQ-RCO IQ3_S, unsloth's UD-Q4_K_XL — every download pinned to
  a Hugging Face commit, SHA-256 verified)
- ROCm/HIP installed — `./setup.sh --check` or `notstrata doctor` names anything missing

## Install

```sh
notstrata setup ink         # writes the model's setup state (the pins, 32K context) - zero questions
notstrata setup ink --plan  # print what it would record, change nothing
notstrata doctor            # what is on disk, per model: notstrata doctor ink
```

`notstrata ink` (upstream's engine) reads the GGUF directly — ready after setup.

## `ink-fast` — the fork's engine

The fork's engine reads a converted Strata-Pack, not the GGUF. One conversion per quant, cached:

```sh
python3 tools/convert/inkling2_gguf_to_pack.py \
        --gguf <models-root>/Inkling-2-Mini-UD-Q4_K_XL.gguf \
        --out "$STRATA_INKLING_PACKS/UD-Q4_K_XL-raw" --no-soa
```

The launcher looks the pack up under `STRATA_INKLING_PACKS` (one `<quant>-raw` or `<quant>` directory per
quant) and needs the Inkling tokenizer exported beside the repo — when it is missing, the launcher prints
the exact command (`terminal/tools/strata_tokenizer.py --gguf … --out tokenizer-inkling2-mini`; the inkling2
pre-tokenizer, not Qwen's).

## Run

```sh
notstrata ink               # upstream's engine (quality)
notstrata ink-fast          # the fork's engine (speed)
notstrata stop              # stop the serve
```

Setup state lives in `~/.notensor/ink-setup.json`.
