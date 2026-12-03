# NoTensorStrata — Qwen3.8-Flash-Next on one 16 GB RDNA2 card

**~900–970 tok/s prefill and 55–68 tok/s decode — the adaptive-depth MTP posture and `--prefill auto`,
shipped as the default (`notstrata ud`).** Decode speed follows
how many drafts the verifier accepts: 68 tok/s on the gate's texts, 50–65 on real agent traffic.

Specialized inference engine for **Qwen3.8-Flash-Next** (qwen4exp:
125B MoE backbone, 6B active, 512 routed experts/layer, the n-gram PLE
table ("engram"), an MTP draft head) on a single consumer AMD GPU (RDNA2,
gfx1030) + system RAM — the x3d-gfx1030 specialization of upstream strata
v0.2.23, climbed tag by tag and gated at every rung. It also serves
**Inkling-2-Mini** through two engines (below). Bit-exact or gate-verified,
blind-gated, and measured.

On the reference box (RX 6800 16 GB + Ryzen 7 5800X3D + 64 GB DDR4,
PCIe 3.0 link, Arch Linux, ROCm 7.2), the validated posture — unsloth's
**UD 3.1 IQ1_S** quant, 140K context, the adaptive-depth MTP chain and
`--prefill auto` (2026-12-03) — measured at the gates of 03.12.2026:

| | |
|---|---|
| prefill (2K / 8K / 16K / 32K prompt) | **636 / 976 / 966 / 933 tok/s** |
| decode, MTP drafting on | gate texts: **68.2 tok/s** (short prompts) · 59.2 tok/s at 16K context · 59.9 tok/s at 72K context (best of 3) · real agent traffic on its own prompts: **50–65 tok/s** |
| MTP drafts accepted | **82.5 %** on the gate's texts (the 11-30 cut's fixed two-token chain: 85.3 % — a deeper chain accepts a little less per draft and emits more per step) · 64.5 tok/s median over real agent traffic (73 requests of 200+ tokens) |
| VRAM peak / host RAM | 15.3 GiB of 16.4 (≈ 1.1 GiB free) / ≈ 34 GiB |

The 18-row release-vs-dev parity table is in
[PROVENANCE-PRIVACY.md](PROVENANCE-PRIVACY.md) (every row within −2.7…+0.2 %),
together with exactly what this repository is and is not.

---

## Quickstart (the only validated configuration)

> **Supported hardware today:** exactly one box — see
> [SUPPORTED-HARDWARE.md](SUPPORTED-HARDWARE.md). Everything else is
> untested; reports welcome.

**0. Requirements** — Arch Linux (CachyOS validated), ROCm with HIP for
gfx1030, 16 GB VRAM GPU, 64 GB system RAM (the 40 GB expert bank is pinned
in host RAM), ≈ 92 GB of fast NVMe for the UD 3.1 shards with the Q8_0 engram
(≈ 66 GB with the IQ4_NL engram), plus the ~40 GB expert pack built from them.

**One-command start** — after the shards are in place,
[`terminal/bin/notstrata`](terminal/bin/notstrata) wraps the whole flow at the
measured posture (put it on your `PATH`, or call it by path):

```bash
notstrata select /path/to/models   # once: the models root (contains UD-IQ1_S/)
notstrata doctor                   # present / missing / what to run next
notstrata build                    # the verified build (the block below)
notstrata pack                     # the pack, from the selected shards
notstrata                          # serve the UD 3.1 rung, port 23420
notstrata parallel                 # batched: 2 slots (gated, see "Memory postures")
notstrata ink                      # Inkling-2-Mini on upstream's engine (quality)
notstrata ink-fast                 # Inkling-2-Mini on the fork's engine (speed)
notstrata stop                     # stop this tree's engine/server
notstrata ram status               # the arena's hugepage pool: 31 GiB reserved at boot; free(1) counts it as used
notstrata ram free                 # release that pool while the engine is stopped (sudo); ram reserve puts it back
```

The models root is remembered in `~/.notensor/models-dir` (shared with
NoTensorLlama's launcher). `ink-fast` needs `STRATA_INKLING_PACKS` pointing at
your Inkling-2 pack directory (the launcher's default is a placeholder — it says
so). **Vision is not in this release**: `notstrata vision` answers "not in this
release" (see the end of this file). The defaults are the reference box's
measured settings: `notstrata` (= `notstrata ud`) serves `--spec 6` with the
latin draft vocab and `--prefill auto` — the engine sizes the prefill chunk to
the card (8,192 tokens on 16 GB) — and exports the four posture switches
(`STRATA_SPEC_PCUM=1`, `STRATA_LOOKUP_CAP_T=3`, `STRATA_B6_MMVQ_ROWS=1`,
`STRATA_PREFILL_EQUAL=0`; the block is step 4 of this Quickstart). On
another card the chunk adapts and the chain calibrates online, but
the speeds in this file are the reference box's. Other hardware follows the
metrics-alignment rule in [AGENTS.md](AGENTS.md).

**1. Build** (HIP, gfx1030 target):

```bash
cd terminal
cmake -S ../engine -B build-x3d -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_ENABLE_HIP=ON \
      -DSTRATA_INKLING2=ON -DSTRATA_MMQ=ON -DSTRATA_MMQ_TAB=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_ORCA_Q4KS_MMQ=ON \
      -DSTRATA_BUILD_INKLING=ON
cmake --build build-x3d --config Release --target strata_kernels inkling2_walk strata strata-inkling -j$(nproc)
```

**Internet is required at configure time**: the native-experts support
(ON by default) git-clones llama.cpp at the pinned commit `3cf03257`
via FetchContent (read the clone's hash back from `build-x3d` if you
want to audit it). Everything else is offline.

**2. Model shards** — the validated quant is unsloth's **UD 3.1 IQ1_S**
(3 shards + the engram); the exact files, sizes and SHA256s are in
"UD 3.1: downloads" below. The serve configs ship with `./models/`
placeholders — point them at your shard directory (`notstrata select
/path/to/models`). The IQ3_XXS GSQ-RCO quant (ukisai's "Swift-1.5" repo,
`strata-swift15.json`) and the `q4B` configs ship for reproducibility of the
earlier blind A/B; they were **not validated** in this release.

**2b. Build the expert pack** — the serve configs read a per-model "pack"
(`pack/<name>/`: the expert blob, the router matrices, the tokenizer) that
is built locally from your shards and is intentionally not part of this
repository:

```bash
notstrata pack            # or: python3 terminal/tools/iq_pack.py --gguf ./models/UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf --out pack/swift15-ud31 --compat-bf16
```

**2c. MTP drafter pack** — the serve configs ship `--mtp pack/mtp-rt-final`;
that pack is also built locally (786 MB), from the public BF16 checkpoint's
MTP block only (HTTP range requests, resumable, SHA256-verified):

```bash
python3 terminal/tools/mtp_fetch.py fetch --out ./models/mtp-bf16 --only mtp.
python3 terminal/tools/mtp_fetch.py verify --out ./models/mtp-bf16
python3 terminal/tools/mtp_pack.py --src ./models/mtp-bf16 --experts q2_0 --out pack/mtp-rt-final
```

With the drafter the engine accepts **82.5 %** of the MTP drafts on the gate's
texts (the fixed two-token chain of the 11-30 cut took 85.3 % — a deeper chain
accepts a little less per draft and emits more per step); over real agent
traffic the posture decoded at a median of 64.5 tok/s (73 requests of 200+
tokens; the engine's own request counters: "drafts accepted N of M"). Drop the
`--mtp`/`--spec` flags from the serve config to run without drafting.

**3. Serve** — `notstrata` (the UD 3.1 rung, port 23420), or by hand from
`terminal/`:

```bash
cd terminal && python3 -m serve.server --engine strata --config serve/strata-swift15-ud.json   # flags via --help
```

(By hand the four posture switches are not set — export the block of step 4
first, or use `notstrata ud`, which does.)

Health check: `curl -s http://127.0.0.1:23420/health` →
`{"status": "ok", "max_context": 140000, "model": "swift-ud31-strata",
"loaded": true, "service": "strata", ...}`. `notstrata stop` stops it.

**4. The measured posture** (the launcher sets all of this for `ud`; it is
the posture every number in this file was measured at — do not add to it
without measuring):

```bash
export GPU_PINNED_MIN_XFER_SIZE=1048576
export STRATA_L3_LOOKAHEAD=0                 # stager measured 36-47% recall: OFF
export STRATA_ROUTE_RESIDENT=1.25            # route-residency mask (2.3B)
export STRATA_ROUTE_RESIDENT_RANKS=6-9
export STRATA_MTP_MIN_P=0                    # step-gated draft early-stop
export STRATA_SPEC_PCUM=1                   # the serve chain's cumulative survival floor: under --spec 6 the chain trims and grows (2026-12-03)
export STRATA_LOOKUP_CAP_T=3                # a prompt-lookup window is taken only up to 3 rows
export STRATA_B6_MMVQ_ROWS=1                # the Q8_0 rows layout: each column's activation fragment read once per weight block
export STRATA_PREFILL_EQUAL=0               # today's prefill cut (full chunks + the remainder): the equal cut is slower on this card; the chunk itself is --prefill auto (8,192 tokens on a 16 GB card)
export STRATA_ROCBLAS_TUNING=terminal/tools/hip/gfx1030-rocblas-7.2.4.txt   # match your rocBLAS: 5.6.0 / 5.4.0 / 5.2.0 tables ship too
export MALLOC_MMAP_THRESHOLD_=268435456 MALLOC_TRIM_THRESHOLD_=4294967296 MALLOC_TOP_PAD_=268435456   # the glibc posture (RDNA2)
```



---

## The UD 3.1 dynamic quant (unsloth UD-IQ1_S)

This is the validated quant: unsloth's **UD 3.1 dynamic quant** of
Qwen3.8-Flash-Next (UD-IQ1_S: 2-bit experts, Q8_0 per-layer embedding
table), measured on the reference box at the shipped posture (140K ctx,
4,000-slot expert cache, the adaptive-depth MTP chain and `--prefill auto`)
at the 03.12.2026 gates: **68.2 tok/s decode** on the gate's texts (59.2 at 16K context, 59.9
at 72K; 50–65 tok/s on real agent traffic — tokens per step follow draft acceptance) with **82.5 %** of the MTP drafts accepted on the gate's texts,
**636 / 976 / 966 / 933 tok/s prefill** at 2K / 8K / 16K / 32K prompts,
15.3 GiB VRAM peak. Against the 11-30 cut of this same release that is
+31 % decode on short prompts (+12 % at 16K, +51 % at 72K) and
+1 / +53 / +47 / +42 % prefill; the 11-30 cut's own comparison to the
mainline (+41 % decode, +32 / +13 / +1 / +3 % prefill over upstream v0.2.23
without the fork) stands below it.

Layer 18 of the stock quant mixes IQ2_S gate with IQ2_XXS up. The
engine runs that pair natively (pointer-table MMQ), but a measured
cold re-prefill of a resumed conversation produced non-finite logits on
that path — so the recommended setup replaces layer 18's up tensor with
a verified IQ2_S re-quant (re-quantized from the original BF16 weights
with the Unsloth imatrix; all other tensors byte-identical; the new
tensor is strictly closer to BF16 than the stock IQ2_XXS, checked
per-expert by the re-quant tool). With that shard the file is
per-layer homogeneous end to end and the pack builds without bypasses.

**1. Build** — the quickstart's block; its MMQ flags are what run the mixed
pair through the pointer-table MMQ (needed for the stock mixed shard,
harmless otherwise).

**2. Shards** — the unsloth UD-IQ1_S GGUF (3 shards) into
`./models/UD-IQ1_S/` (the serve config
[terminal/serve/strata-swift15-ud.json](terminal/serve/strata-swift15-ud.json)
ships with that placeholder), then replace shard 2 with the homogenized re-quant
(37,620,524,512 bytes, `Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf`):

```
sha256  7f048fd00b9f5dbae04507d92014d6678a6ee67524003afbb1af32a24e94d1f5
```

Source: shard 2 of `tokiryo/Qwen3.8-Flash-Next-UD-IQ1_S-Strata-GGUF`
(Hugging Face), built by that repo's `fix_iq1s.py` — a verifiable
re-quant of layer 18's up tensor from the original BF16 weights with
the Unsloth imatrix, self-checked per-expert to be strictly closer to
BF16 than the stock IQ2_XXS. All other tensors are byte-identical to
unsloth's.

Serve the stock mixed shard only if you accept the cold-reprefill NaN
risk described above.

**3. Pack and profile** — build the UD pack (with `--compat-bf16`: the
hyper-connection tensors convert to BF16 for the dense read) and use the
shipped UD expert profile:

```bash
notstrata pack            # or: python3 terminal/tools/iq_pack.py --gguf ./models/UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf --out pack/swift15-ud31 --compat-bf16
```

The UD expert profile the config loads (`data/expert-profile-ud31.bin`)
ships with the repo.

**4. Serve** — `notstrata` (same as step 3 of the quickstart); the UD serve
config is [terminal/serve/strata-swift15-ud.json](terminal/serve/strata-swift15-ud.json).
The shipped configs use the **campaign tokenizer** (`tokenizer-sharp/`
in the repo root — template `qwen3.8-froggeric-v22.5`: an extended
reasoning-effort ladder plus tool-call and response-length guards, over
the stock GGUF template). The pack's own stock tokenizer stays at
`pack/*/tokenizer` and remains the fallback.

Environment (measured posture, set by the launcher): `STRATA_HIP_PROMPT_F16=1`
and `STRATA_ROCBLAS_TUNING=terminal/tools/hip/gfx1030-rocblas-7.2.4.txt` (match
the table to your installed rocBLAS — 5.6.0 / 5.4.0 / 5.2.0 tables ship too;
`terminal/tools/hip/tune_rocblas.cpp` is the tuner).

Sampler (official thinking-mode spec): temperature 1.0, top_p 0.95,
top_k 20, **min_p 0.0**, presence 0.0, repetition_penalty 1.0. One
deployed deviation: the serve configs ship `min_p: 0.05` — an
engine-author-recommended noise-floor cut, live since the quality
campaign (all scored runs from 8/30 onward used it; the 18/30 baseline
predates it). The UD rung ships `--spec 6 --spec-min-p 0.4` with the latin
draft vocab and the adaptive-depth chain (2026-12-03; `--spec 2` before), and the
drafter gate `STRATA_MTP_MIN_P=0` (step-gated early-stop — a different
knob from the sampler min_p).

**Vision (optional)** — **not in this release** (see the end of this file);
the 06.11. notes: the mmproj runs out-of-process on the CPU
(`build-vision/bin/strata-vision`: ~1 GB system RAM, **0 VRAM**; the
text engine is untouched). Build the `strata-vision` target, drop any
F16 mmproj GGUF for this model family next to the shards, and add a
`vision` block to the serve config — `strata-swift15-q4B-vision.json` (not shipped)showed the block shape. Measured then on the UD rung: image answers
correct, VRAM free unchanged.

## UD 3.1: downloads, artifacts, and postures

### Shards — into `./models/UD-IQ1_S/`

| file | bytes | sha256 | source |
|---|---|---|---|
| `…UD-IQ1_S-00001-of-00003.gguf` (metadata/tokenizer) | 10,946,618 | `df6ba2c00267aa4853231fdb203ba76b67b7eadcfb372df65842760b9efa1a8d` | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ1_S), unchanged |
| `…UD-IQ1_S-00002-of-00003.gguf` (**homogenized**, required) | 37,620,524,512 | `7f048fd00b9f5dbae04507d92014d6678a6ee67524003afbb1af32a24e94d1f5` | [tokiryo/…UD-IQ1_S-Strata-GGUF](https://huggingface.co/tokiryo/Qwen3.8-Flash-Next-UD-IQ1_S-Strata-GGUF), or reproduce with its `fix_iq1s.py` (BF16 source tensor at offsets 43319528192–44997249791 of `BF16/Qwen3.8-Flash-Next-BF16-00004-of-00008.gguf`) |
| `…UD-IQ1_S-00003-of-00003.gguf` — **engram (per-layer embedder), pick one** | | | |

Engram options (the n-gram per-layer embedding table; both served with
sharp text on the reference box):

| engram | bytes | sha256 | source | note |
|---|---|---|---|---|
| **Q8_0** (higher fidelity; the reference posture) | 54,400,261,312 | `010c59b1813dda4d6167cae3ffdfb1afeedc4009a2292c55287bbefad8ff0c01` | no public mirror identified at release time — verify against this hash from wherever you obtain it | the reference posture's engram |
| **IQ4_NL** (official, 25 GB smaller) | 28,800,138,432 | `05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6` | the unsloth repo above — the same file ships in UD-IQ1_S, UD-IQ1_M and UD-IQ2_XS | fully supported alternative |

### MTP drafter (optional, recommended)

Built locally (see quickstart step 2c): the 31 `mtp.*` tensors fetched
from the official `Qwen/Qwen3.8-Flash-Next` checkpoint (HTTP range
requests, resumable, SHA256-verified), packed to ~786 MB →
`pack/mtp-rt-final`. Without it, drop `--mtp/--spec`. Unsloth also
ships ready-made MTP GGUFs at
[unsloth/Qwen3.8-Flash-Next-GGUF → MTP/](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/MTP)
(BF16/Q8_0/Q4_K_M, plain and shared-expert variants) — whether Strata
loads those directly as `--mtp` is **untested**; the fetch+pack flow is
the verified one.

### Vision projector (optional)

> **Not in this release.** The vision path is untested on the 0.2.16 reader
> tower; `notstrata vision` answers "not in this release" and the vision configs are not
> shipped (see "What is not in this release" below). The notes in this section describe
> the 06.11. state and are kept for the record.

Any mmproj GGUF for this model family works with `strata-vision`
(CPU-side, ~1 GB RAM, **0 VRAM**). Public options:
[ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main)
→ `mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf` (907,543,520 B,
`cd1140f4…` — the reference box's projector is the same size with hash
`a04e5ed7…`, i.e. a sibling export, not byte-identical), and
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` →
`mmproj-Qwen3.8-Flash-Next-BF16.gguf`. The public files have not been
run through `strata-vision` on the reference box; the block shape is in
the vision section above.

### The routing predictor ("crystal predictor") — not used

The fork's routing predictor is **not part of the shipped posture**:
steering the expert cache with it was measured and refuted (decayed
usage already beats a perfect static top-85 oracle). The shipped cache
order comes from [`data/expert-profile-ud31.bin`](data/expert-profile-ud31.bin)
(collected routing traces) — there is nothing else to download.

### Official sampler parameters (thinking mode)

temperature 1.0 · top_p 0.95 · top_k 20 · **min_p 0.0** · presence 0.0 ·
repetition_penalty 1.0. The shipped serve configs deviate in one
setting: `min_p 0.05`, an author-recommended noise-floor cut. Drafting:
`--spec 6 --spec-min-p 0.4` with the latin draft vocab and
`STRATA_SPEC_PCUM=1` (the adaptive-depth chain; `--spec 2` before
2026-12-03) with `STRATA_MTP_MIN_P=0`. Environment
posture: `GPU_PINNED_MIN_XFER_SIZE=1048576`,
`STRATA_HIP_PROMPT_F16=1`, `STRATA_L3_LOOKAHEAD=0`,
`STRATA_ROUTE_RESIDENT=1.25`, `STRATA_ROUTE_RESIDENT_RANKS=6-9`,
`STRATA_ROCBLAS_TUNING=terminal/tools/hip/gfx1030-rocblas-7.2.4.txt` (match the
table to your rocBLAS version; `terminal/tools/hip/tune_rocblas.cpp` is the tuner).

### Optional: the overthinking penalty

[`data/overthinking-logit-bias-qwen3.8.json`](data/overthinking-logit-bias-qwen3.8.json)
— 56 token IDs at −2.0 (arXiv:2606.00206 Table 8 markers plus the
paragraph-start forms). Load it as the `logit_bias` field of a chat
completion request: paper-measured 12–23% shorter chain-of-thought
with preserved accuracy; harmless on this rung in our A/B.

### Memory postures

| posture | settings | status |
|---|---|---|
| **16 GB VRAM, 64 GB RAM** (reference) | the shipped config as-is: 140K ctx, 4,000 expert slots, `--spec 6` + the latin draft vocab and `--prefill auto` (2026-12-03), `--pcie-frac 0.30`, 6,144 MiB conversation cache, single slot | measured (the 03.12.2026 gates): 68.2 tok/s decode with adaptive-depth MTP drafting (82.5 % drafts accepted), 636–976 tok/s prefill, VRAM peak 15.3 GiB (≈ 1.1 GiB free), ≈ 34 GiB host RAM; a 139.5K-token prompt read at 927 tok/s at this cut (VRAM peak 15.4 GiB - the KV cache is reserved at start) |
| **parallel** | `--batch 2 --slots 2` → 2 × 64K ctx | gated at reduced context (see "What is not in this release"): each slot costs VRAM like the main one; the launcher's 64K default needs ~1 GiB more than the gated runs (see `docs/BATCHING.md`) |
| **12 GB VRAM** | **not measured on the reference box** — starting point: `--max-context 100000 --expert-cache 3000 --conversation-cache-mib 4096`; the fp16 KV cache scales linearly with context, each slot doubles it; verify your own metrics before relying on it | untested here |
| **less system RAM** | the posture assumes 64 GB (CPU expert pool + DMA staging + the vision process). At 32 GB, reduce `--conversation-cache-mib` first; 16 GB system RAM is not validated | partially measured |

### Host memory: give the expert arena hugepages (recommended, 64 GB RAM boxes)

The engine's 31 GiB expert arena is pinned host memory. With the Linux default (`vm.nr_hugepages=0`, transparent huge pages `always`) it sits on THP pages, and every engine start/stop plus a busy desktop (a browser) scatters the zone's free 2 MiB blocks; page faults then trigger memory compaction, and while the kernel moves pages the AMD KFD **evicts the engine's GPU work**. The symptom is bimodal decode on the same conversation: 42–46 tok/s one request, 26–35 the next, at the same expert-cache hit rate and draft acceptance — the engine's threads wait for the GPU. The engine has always wanted hugepages for the arena (`MAP_HUGETLB unavailable (needed 15951 2 MiB pages, vm.nr_hugepages=0)` in its log); reserve them at boot, before the desktop starts:

```
# /etc/sysctl.d/90-strata-hugepages.conf   (then reboot)
vm.nr_hugepages = 16000      # the arena needs 15,951 pages of 2 MiB = 31 GiB, all or nothing
vm.swappiness = 60
```

On the reference box this moved the kernel's eviction counter at engine load from 33–72 s to 21 ms, and a real agent workload (7–26K context, browser running) from 26–39 to 42–46 tok/s with the counter flat. It needs the 31 GiB to be free at boot, so it is for 64 GB boxes; on 32 GB the arena stays on THP — there, reboot before long sessions, avoid repeated engine restarts, and keep the desktop's memory use low. `notstrata doctor` reports the reservation; `STRATA_NO_LARGEPAGES=1` returns the engine to THP pages.

The pool is reserved, not used: `free` counts its 31 GiB as "used" even with no engine running
(`MemAvailable` and `grep HugePages_ /proc/meminfo` show the truth). `notstrata ram status`
explains it; `notstrata ram free` releases the pool while the engine is stopped when you need
the RAM for something else, and `notstrata ram reserve` puts it back before the next serve.
`notstrata heal` counts the pool as available when it waits for the RAM to drain.

## Inkling-2-Mini (two engines)

The same tree serves **Inkling-2-Mini** through two engines, both gated at
this release (reference box, UD-Q2_K_XL, 32K context):

| launcher | engine | decode | prefill (2K / 8K) | VRAM | why |
|---|---|---|---|---|---|
| `notstrata ink` | upstream's Inkling-2 engine (`strata-inkling`) | 38.6 tok/s | 184 / 178 tok/s | 11.2 GiB | the quality choice: against an fp32 CPU reference on one 2,062-token sequence, its top-1 token agrees 98.3 % of the time where the fork's engine agrees 86.2 % (the fork computes in lower precision by design) |
| `notstrata ink-fast` | the fork's own Inkling-2 engine | 56.8 tok/s | 545 / 510 tok/s | 12.6 GiB | the speed choice: +47 % decode, ~2.9× prefill over upstream's engine |

The fork's engine reads a converted pack (`STRATA_INKLING_PACKS`, built with
`terminal/tools/convert/inkling2_gguf_to_pack.py`); upstream's reads the GGUF
directly. Upstream's six-cell prefill table (the certified Inkling-2 table) on
the fork's engine, measured at this release's gate on an idle box:
1116 / 1127 / 1135 / 943 / 782 / 842 tok/s — and the 11-30 cut's
1117 / 1127 / 1138 / 1145 / 1020 / 1048. The serve probe (`ink-fast`: 56.9 tok/s,
545 / 510 tok/s prefill) and the first three cells are unchanged; the IQ3_XXS 8K
cell and both IQ4_XS cells read 18-25 % lower in this tree, reproducibly over
three runs, and are under investigation. `notstrata ink` (upstream's engine) is
unaffected.

## Community hardware PRs (the attestation ladder)

Hardware-support changes land through a signed attestation flow — the
git tree is the ledger, there is no central database, and the PR author
is never a trust point. In short: generate a per-machine ed25519 key,
write the minimal patch, run `tools/hw/hwprobe.sh --role submission
--dry-run` (prints the challenge-derived benchmark parameters), then run
it for real — it benches the engine 7× at those parameters and produces
a signed bundle. Other machines with the same hardware class re-run the
same derivation and file confirmations; three distinct machines/keys
promote a submission from `untested/community` → `corroborated` →
`validated`, and every anomaly (key reuse, rebinding, copied timings,
band violations) surfaces as a review flag, never silence. The full
protocol, the threat model, and the reviewer checklist:
[docs/HW-ATTESTATION-PROTOCOL.md](docs/HW-ATTESTATION-PROTOCOL.md).

## Tools

- `instrument/agentic_repro.py` — the scored 30-turn multi-turn
  degeneration instrument (three shape signatures; cap discipline at
  `--max-tokens 4000`). Quality claims about this stack are scores from
  this, not vibes. Specification: the companion paper, Appendix B.
- `q4_sweetspot_build.py` — the verified Q4-class hybrid builder
  (round-trip validated against the engine's dequantizer semantics).
- `terminal/serve/*.json` — serving configurations: the validated UD 3.1
  (`strata-swift15-ud.json`) and the two Inkling-2-Mini ones; the q4B pair
  and the IQ3_XXS configs are kept for reproducibility of the blind A/B (not
  validated in this release).

## Convicted switches — never re-enable without a scored run

`STRATA_SPEC_PROB` (distribution-tail resamples) · `STRATA_FUSE_WAIT`
(stale PCIe cachelines) · `STRATA_POOL_L1_QUANT` (dtype-slice overwrites) ·
`STRATA_DOORBELL_STORE` (posted-store race) · `STRATA_ROUTE_RESIDENT_MTP`
(biases the GPU-resident drafter, −33 % acceptance).

## What is not in this release (and why)

- **Vision** (`notstrata vision`, the two vision serve configs): the vision path is
  untested on the 0.2.16 reader tower. The mode answers "not in this release"; the
  configs (`strata-swift15-vision.json`, `strata-swift15-q4B-vision.json`) are not shipped.
- **Validated on the reference box only**: the UD 3.1 serve (solo and batch-2) and the
  two Inkling-2 engines (`ink`, `ink-fast`). The 14 upstream serve configs for other models
  ship as upstream ships them and were not run here.
- **The IQ3_XXS GSQ-RCO quant (ukisai's "Swift-1.5" repo) and the `q4B` serve
  configs**: shipped for reproducibility of the earlier blind A/B; not validated in
  this release (the gates ran the UD 3.1 IQ1_S and the two Inkling-2 engines). MTP
  drafting on the UD 3.1 shards **is** the shipped posture — through the separate
  drafter pack (`pack/mtp-rt-final`), not through layers inside the shards.
- **Developer diagnostics** inside the engine binaries (`inkling2_walk --chain-test` and
  the other walk test modes): developer-only, pre-existing faults; not a supported path.
- **Batched serving** (`notstrata parallel`): gated for this release at reduced context —
  Inkling-2-Mini, 2 slots: two concurrent requests at 58.0 / 58.9 t/s (12.4 GiB); UD 3.1 at
  32K context, 2 slots: 17.5 / 18.5 t/s per request, solo afterwards 46.9 (14.1 GiB). The
  launcher's default context for the mode (65536) needs ~1 GiB more VRAM than these runs.

## Release notes (2026-12-03): the adaptive-depth posture and the prefill chunk

Two changes on the 11-30 cut, same weights and same VRAM — both shipped as the
default by `notstrata ud`.

**Decode - adaptive depth.** The 11-30 cut drafted a fixed two-token MTP chain (`--spec 2`). This cut reads the
drafter's own confidence, calibrated online against what the verifier actually accepts, and keeps a draft only while
its running product clears the marginal row's breakeven: on predictable text the window grows to six rows, on hard text
it stops at two or three. A prompt-lookup window is taken only up to three rows, and the Q8_0 dense projections run a
rows layout that reads each activation fragment once per weight block.

**Prefill - the chunk.** The 11-30 cut read prompts in 2,048-token chunks. On a 16 GB card the engine streams the
experts it cannot hold, and every chunk pays that sweep once however many tokens it carries (measured: 60 % of the
expert GEMM per chunk is the sweep, the rest is per token). The serve now takes the engine's own fit (`--prefill auto`):
8,192-token chunks on this card, lending 2,898 of the 4,416 resident expert slots to the prompt path while a prompt is
read and refilling them after it (~0.3 s once per long prompt) - a 14K prompt is 2 passes instead of 8, a 28K prompt 4
instead of 15. The prefill keeps today's cut (full chunks + the remainder); the engine's equal-cut rule is switched off
because it is the slower cut on this card.

Four environment switches carry the posture (`STRATA_SPEC_PCUM=1`, `STRATA_LOOKUP_CAP_T=3`, `STRATA_B6_MMVQ_ROWS=1`,
`STRATA_PREFILL_EQUAL=0`) plus `--prefill auto` in the config; unset, the engine is byte-identical to the 11-30 cut.

Measured on the reference box with the same gate as the 11-30 cut (decode tok/s, higher is better; the decode rows are
the pcum-s6e gate's, the prefill rows the pfill-auto gate's - both PASS, quality gates included):

| row | 11-30 cut | this cut |
|---|---:|---:|
| decode, short context | 52.0-52.3 | **68.2** |
| decode, 16K context | 52.6-52.7 | **59.2** |
| decode, 72K context (best of 3) | 39.6 | **59.9** |
| prefill 2K / 8K / 16K / 32K (tok/s) | 618-636 / 627-640 / 651-659 / 650-660 | **636 / 976 / 966 / 933** |
| VRAM peak | 14.6-15.3 GiB | 15.3 GiB (same run-to-run band) |

Quality gates (math, facts, 32K needle) pass as before; speculative verification keeps the target's distribution, so
answers are unchanged at temperature 0. The decode gain is in tokens per step, not in the model; the prefill gain is
the same sweep paid fewer times - each pass over the experts serves four times as many tokens.

## License

See `LICENSE` (inherited from upstream strata, v0.2.23; this fork adds no
new license terms). Upstream's README and agent notes of the first import are
preserved as `README-upstream.md` / `AGENTS-upstream.md`.
