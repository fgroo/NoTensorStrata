# Muse Glimmer 1.5 30B (`glimmer15`)

Served through the dedicated `strata-glimmer15` HIP engine (`notstrata glimmer15` / `notstrata glimmer15-128k`)
with BF16 MMVF default ON, DFlash2 speculative decoding, and V2 single-hash `rocBLAS` HHS prefill tuning.

Verified on one RX 6800 16 GB (hermetic TheRock `10.4.0` `shell5-v3`, `W8_SDOT4=256`, BF16 MMVF ON, official sampling):

| quant / posture | platform | prefill tok/s | decode tok/s (`128` tok, `cache_prompt=0`) | VRAM | notes |
|---|---|---|---|---|---|
| **`FQ4-hybrid`** (chat template, `effort=low`, `drafter.fq4`, `512` tok) | Linux (`lib=4fa9e3aad700c2a0`) | **451.3** (2.6K) · **291.8** (7.9K) · **287.9** (18.4K) | **24.8** (2.6K) · **22.8** (7.9K) · **21.0** (18.4K) off | `13.91 GiB` | `cache_prompt=0` real docs *(128-tok `1.7K`: `512.6 / 50.6`, `tau=5.45`, greedy `40.2 / 20.5`)* |
| **`FQ4-hybrid`** (raw continuation, no chat template) | Linux (`lib=4fa9e3aad700c2a0`) | **505.4** (1.4K) · **449.5** (4K) · **343.8** (15.2K) | **19.7 / 20.7 / 19.7** off (`tau=0.57–1.43`) · **16.4 / 25.1 / 37.6** greedy | `13.91 GiB` | `15.2K` greedy hit `tau=6.64` (`93/210`) |
| **`IQ2_XXS`** (chat template, `effort=low`, DFlash `Q4_K`, `512` tok) | Linux (`lib=4fa9e3aad700c2a0`) | **450.2** (2.6K) · **384.8** (7.9K) · **313.8** (18.4K) | **27.9** (2.6K) · **26.3** (7.9K) · **23.9** (18.4K) off | `9.98 GiB` | `cache_prompt=0`, saves `~3.9 GiB` VRAM vs `FQ4-hybrid` *(128-tok `1.7K`: `489.5 / 23.7` off, `28.1 / 22.0` greedy)* |
| **`IQ2_XXS`** (`q4_0`, `--vram-reserve-mib 2048`) | Windows 11 (`lib=b0762f57bc844fff`) | **470.2** (1.7K) · **319.8** (16.9K) | **24.1** (1.7K, `tau=2.794`) · **21.8** (16.9K, `tau=1.071`) | `9.98 GiB` | official sampling (`temp=1.0, top_p=0.95, top_k=64`), `0` `error 719`; `FQ4-hybrid` spills at `4K` on `<=16 GiB` desktop |

## Quant formats & repacking

Two tools manage Glimmer 1.5's `FQ4_256` containers and lean 16 GiB recipes:

1. **Pure lossless `FQ4_256` (single checkpoint, recommended for fidelity)** — [glimmer_lean_quant.py](../../tools/glimmer_lean_quant.py) repacks Meta's official `Muse-Glimmer-1.5-30B-INT4` (`fractional_q4`, `gs=256`, `4.125 bpw`) bit-for-bit (`-8.3%` vs `Q4_K`, zero re-quantization error):

   ```sh
   python3 tools/glimmer_lean_quant.py --plan
   python3 tools/glimmer_lean_quant.py --repack-fq4 /path/to/Meta-INT4 /path/to/out/fq4 --unpermute-rope
   python3 tools/glimmer_lean_quant.py --repack-fq4 /path/to/Meta-INT4-assistant /path/to/out/fq4 --assistant --unpermute-rope
   ```

   - Pure `FQ4_256` takes `12.74 GiB` target + `1.68 GiB` drafter GPU weights (`14.42 GiB` before workspace/KV), which is very tight alongside DFlash2 on a `16 GiB` card (fits cleanly with `--no-draft` or on `>= 20 GiB` cards).

2. **Single-checkpoint lean GGUF (no splicing, fits 16 GiB + DFlash2)** — emit a `llama-quantize --tensor-type` recipe from one checkpoint (`q4k-lean-12g` = `11.92 GiB` target, `q4k-lean-11g` = `11.34 GiB` target):

   ```sh
   python3 tools/glimmer_lean_quant.py --emit-gguf-recipe q4k-lean-11g
   ```

3. **`FQ4-hybrid` (default 16 GiB + DFlash2 container — cross-checkpoint caveat)** — [build_glimmer_hybrid.py](../../tools/build_glimmer_hybrid.py) keeps attention (`q/k/v/gate/o`), `output.weight`, `token_embd.weight`, norms, and un-swapped FFNs (`306` tensors) from Meta's QAT `FQ4_256` pack, and swaps `112` interior FFN matrices (`88 IQ3_S`, `16 IQ2_S`, `8 IQ3_XXS`) from Unsloth's BF16-derived `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` (`11.28 GiB` GPU weights, `-1.45 GiB` vs pure `FQ4_256`):

   ```sh
   python3 tools/build_glimmer_hybrid.py \
     --src-json /path/to/fq4/target.fq4.json \
     --src-bin  /path/to/fq4/target.fq4bin \
     --gguf     /path/to/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
     --out-dir  /path/to/fq4-hybrid
   ```

   > **Quality caveat:** `FQ4-hybrid` splices tensors across two different checkpoints (Meta QAT INT4 + Unsloth BF16-derived `UD-IQ3_XXS`). It is coherent and passes 12K needle/toolcall/multi-key checks (`3/3`), which is why it is used for `16 GiB` + DFlash2 headroom, **but it has not yet been PPL/KL-benchmarked against pure `FQ4_256` or `BF16`**. If you want guaranteed single-checkpoint numerics on 16 GiB, use `q4k-lean-11g`/`12g`, pure `IQ2_XXS`, or pure `FQ4_256` (`--no-draft`).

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
