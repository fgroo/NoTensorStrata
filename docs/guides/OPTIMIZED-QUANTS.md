# Optimized quants — what has RDNA2 kernels, and what is next

Every row carries its evidence: the parity harness and row counts, or the gate date and its verdict file.
Nothing below is a promise — the "to be optimized" list is the owner's to order, and a quant ships only when
the output is proven unchanged and the speed is measured. Where the sources disagree, this page says so.

> **Per-family detail (2026-12-27):** this page stays the cross-family summary. The per-family
> optimization-state matrices — one row per served quant recipe, with verified `file:line` kernel
> pointers, env toggles and the evidence column — now live in `models/<family>/quants/STATUS.md`
> for all five families (`nemochonk`, `qwen4`, `qwen38fn`, `glimmer15`, `inkling2mini`), beside the
> Tier-2 slot headers those rows describe. Where a row here and a STATUS.md row disagree about
> *current* tree facts (line numbers, MINB default, kernel names), the STATUS.md row is the one
> verified against this tree; this page's history rows stay as written.

>
> Type ids are ggml's, per `engine/include/strata/quant/types.hpp`: IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18,
> IQ1_S=19, IQ4_NL=20, IQ3_S=21, IQ2_S=22, IQ4_XS=23, IQ1_M=29, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13,
> Q6_K=14, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, NVFP4=40, Q2_0=42; the fork's trellis types
> TQ2_T=144, TQK6=145, TQK7=146, TQP5=147, TQP6=148, TQP7=149.

## Optimized — dedicated RDNA2 kernels, verified parity, gated

### q40 / qwen4exp-q4_lite (2048 × 512; default quant UD-IQ3_XXS)

| Formats | What the kernels are | Verification | Speed evidence |
|---|---|---|---|
| **EXPDEC expert kernels** — IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ3_S(21), IQ2_S(22), IQ4_XS(23) | The group-decode experts with activations staged once: gate/up parameterized XB=64 (n_embd 2048) and down16 HB=16 (n_ff 512), homogeneous gate/up only; never takes IQ1_S(19)/IQ1_M(29) | Commits a5f0f9161 (gate/up) + 777209a47 (down16) on dflash2-q4, independently verified by kestrel: `iq_multi_parity` off vs on IDENTICAL (bitwise everywhere it ran); release-build run 06.12 18:16: **105 bitwise-equal rows**, failures exactly the pre-existing set (Q5_1 ×14, Q4_K ×1, Q5_K ×1 — dense-matvec rows vs the old kernel, rel ≤ 1.2e-07, pre-existing by construction) | expdec_bench @2048×512: gate/up IQ3_XXS(18/21) T=1 29.2→20.9 µs (−28.4 %), T=4 −14.3 %; down 18/21 T=1 28.1→15.8 µs (−43.8 %), all(gu+down) T=1 −35.9 %; end-to-end pinned serve: +2.8 % think / +3.7 % essay at 5,178 resident experts; combined stack +7.8..+14 % over the posture. **GATED**: stack-r1/r2/r3 PASS 3/3 on b28a656c5 (2026-12-06): prefill 2K 1613.1–1614.5 / 8K 2097.0–2098.2 / 16K 2127.3–2129.0 / 32K 2080.3–2081.3 tok/s; decode short 113.3–114.7, 16K 94.7–106.5, 72K 81.4–89.9 tok/s; q_math/q_facts/q_needle_32768 PASS; VRAM peak 15.57 GiB; 0 ms eviction (verdicts note the box was busy — floors, not idle-box numbers) |
| **IQ2-class + IQ1_M DOWN expert kernels** — IQ2_XXS(16), IQ2_XS(17), IQ2_S(22), IQ1_M(29) added to STRATA_D_FMTS | The same down-kernel template instantiated for the 2-bit / IQ1_M down projections (GSQ-RCO and UD-IQ2_* packs were refused before: "layer 1's experts are IQ1_M/IQ2_XXS (types 29/16), which this engine has no GPU kernels for") | gsq-experts 103f4bcf7, merged 99fdfd48f; parity: the nine new grouped pairs (IQ2_S, IQ3_S, IQ1_M gate/up × the new downs) all "bitwise equal to the old kernels" at 2048×512 (`adopt-parity-on.out`); additive-instances cost measured within the boot lottery (−3 % short / −6 % 16K / +2 % think, no consistent sign) | Part of the gated stack above (the stack gates ran after both merges). Manifest row gsq3xxs: "Gate-verified reference quant (stack-r1..r3)" |
| **IQ1_S (19) expert / MMVQ / BF16 kernels** | `Fmt<19>::dot` = the tree's vec_dot_iq1_s_q8_1 with Split<19> decode-once, X(19) in all three FMTS lists (GU / D / MMVQ) wherever IQ1_M sits | iq1s-q4 f5632a367, merged 249f0e60b; kestrel's release check 06.12 18:16–18:40: **32 new IQ1_S rows, all bitwise** (the 105-row total) | No separate gate row — verified by parity inside the release check; the stack gates cover the merged tree |
| **Wave32 DFlash2 Q4 GEMM (the drafter)** — Q4_0 (2), the DFlash2 drafter pack format (`dflash2-q4-q4.pack`, packed `--q4_0`) | `df2_q4_auto` gfx103x table: rows ≤ 640 → variant 55 (4 warps × 2 rows × unroll 4), above → 81 (1 × 4 × 1); signed-nibble variants 50..85 = base shapes 10..45 + 40 (bit-parallel q−8 conversion, no xsum term; every variant bitwise the same results) | 260cfd793, merged b28a656c5; dflash2_gemm_bench 228.8 µs vs v17's 285.7 µs; IDENTICAL 64/64 | **GATED**: inside stack-r1..r3 (the adopted stack = DFlash2 q4 pack + Wave32 table + EXPDEC + --kv-resident 32768). EXPDEC defaults on RDNA2 for q40 via the launcher env (STRATA_EXPDEC=1 R=2 MINB=4 DOWN=1 DR=4; STRATA_EXPDEC=0 disables) |
| **`fdot2` QSA + V2 multi-hash `rocBLAS` HHS** (FP16->FP16, FP32 compute) | Packed `fdot2` QSA attention path + content-addressed V2 multi-hash `rocBLAS` table (2026-12-24 `lib=5b94a883ea0a6069,76a286461816ba05`, 232/232 tuned rows, `1.645×` aggregate; current Linux `lib=4fa9e3aad700c2a0`) | Commit `f96e5d5e4` (2026-12-24); 20/20 needle ladder to 200K · 4/4 tool calls | User-path RX 6800 (`GSQ3XXS`, DFlash2, `nvfp4` KV): **2,296** PP (15.2K) · `1,628 / 2,102 / 2,275` (2K / 7.4K / 43.6K) · **114.0–122.2** decode (56.5% acc) · `14.16 GiB` |

### q38 / qwen38fn (Flash-Next, 2560 × 640; served pack UD-IQ1_S)

| Formats | What the kernels are | Verification | Speed evidence |
|---|---|---|---|
| **IQ1_S (19)** dense side (+ IQ2_XXS(16)/IQ2_S(22) gate-up experts, Q2_0(42) downs on inherited instantiations) | The pack census (27.11, native_experts.txt): all 48 layers d_type 42, gate/up 16 ×35 / 22 ×13, zero type 8/20/40 — the expert dispatch unchanged by the fork's default flips; IQ1_S tensors ride the iq1s-q4 kernels above | Served and **gated**: release gate 12-05 (UD-IQ1_S): prefill 616.9 / 637.1 / 658.5 / 666.7 tok/s, decode 50.6 short / 51.2 @16K / 42.8 @72K, quality gates PASS, VRAM 14.89 GiB (measured under memory pressure, 19 s eviction at start); release-tree gate 12-06: prefill 636–640 / 626–670 / 685–702 / 679–702, decode 47.5–50.6 @16K, 43.3–43.8 @72K, parity table within −5 % of dev's rows | The fork's EXPDEC supports this geometry (2560×640 gate/up, types 16/17/18/21/22/23) and is bitwise-proven there, but is **not default-on for q38** (the launcher env block is q40-only; the gfx1030 defaults table does not set it). Upstream's claim where it runs: 11–23 % off gate/up decode at T=1..4 — an enablement candidate, not a shipped default. **2026-12-24 NVMe user-path run (`2134e7a36`):** `UD-IQ1_S` + `54.4 GB` `Q8_0` engram + MTP, `READY 44 s`, `0` post-warmup eviction pauses; **1,085–1,091** PP (15.2K) · **1,019–1,024** PP (5.8K) · `439–450` PP (1.3K) · **57.9–66.0** decode (`76.4` greedy 1.2K) · `15.84 GiB` (`15.25 GiB` `no-vision`) |

### glimmer15 (Muse Glimmer 1.5 30B; default `FQ4-hybrid` + optional `IQ2_XXS`)

| Formats | What the kernels are | Verification | Speed evidence |
|---|---|---|---|
| **`FQ4-hybrid` / `IQ2_XXS` + `BF16×FP32` MMVF drafter** | Single-pass Glimmer `T<=16` IQ/FQ4 kernels + `BF16×FP32` MMVF drafter kernel (default ON; `STRATA_GLIMMER_BF16_MMVF=0` disables) + V2 multi-hash `rocBLAS` table | Commits `15121fb81`, `f96e5d5e4` (2026-12-24); **64/64 stdio parity** + exact greedy BF16 MMVF parity | `FQ4-hybrid` + DFlash2 (`14.88 GiB`): **463.7** PP / **59.2** dec (1.4K) · **315.3** PP / **22.2** dec (15.2K); `−7.8%` draft ms/round. Optional `IQ2_XXS`: `10.93 GiB` VRAM, **23.6** tok/s @15K |

### nemochonk (`Ultra`; DMTP-5 + Vision, 17% experts in VRAM)

| Formats | What the kernels are | Verification | Speed evidence |
|---|---|---|---|
| **Zero-spill Wave32 GEMV + V2 multi-hash `rocBLAS`** | Standalone NemoChonk HIP runtime (`strata-nemochonk`) with zero-spill Wave32 GEMV across all 878 active `gfx1030` kernels + V2 multi-hash `rocBLAS` table | Commit `f96e5d5e4` (2026-12-24); ELF audit: `0` VGPR spills; user-path speed run | **762.6** PP (16.4K) · `665 / 989 / 822` (2K / 7.4K / 43.6K) · **44.7** dec (+7% zero-spill GEMV) · `14.37 GiB` |

### inkling (Inkling-2-Mini; unified `strata-inkling`, `UD-IQ1_S` / `GSQ-RCO-IQ3_S`)

| Formats | What the kernels are | Verification | Speed evidence |
|---|---|---|---|
| **26 split per-quant GGUF MoE decode kernels** — `IQ1_S(19)`, `IQ3_S(21)`, `IQ2_XXS(16)`, `IQ2_XS(17)`, `IQ2_S(22)`, `Q2_0(42)`, `IQ4_XS(23)`, `Q4_K(12)`, `Q5_K(13)`, `Q6_K(14)`, `IQ4_NL(20)`, `Q4_0(2)`, `Q8_0(8)` | Standalone templated `k_moe_direct_w13_situ_gguf<T>` + `k_moe_direct_w2_par_gguf<T>` (`sA[1280]` LDS for `inter=1152`, hoisted FP32 `IQ1_S`/`IQ3_S`, uniform `__syncthreads()`) eliminating cross-quant VGPR inflation from the monolithic `83/78`-VGPR kernels | Commit `188a219a4` (2026-12-24); ELF X-ray: all 26 kernels **`22–40` VGPR, `0` spills**; 3× bit-exact `h1499` determinism + 4/4 **160/160 real-text greedy parity** (`q8=0/1 × DFlash2`) | MoE decode **1.57–1.63× faster** vs monolithic (`w13`: `7.01 -> 4.47 ms`, `w2`: `3.90 -> 2.40 ms` on `IQ1_S`). `q8=0` plain decode: `46.5` (`IQ1_S`) / `43.7` (`IQ3_S`) |
| **`Q8_G32` `sdot4_i32` trunk shadow** (`qkvrg` + `wo`) | 15 pure Wave32 `sdot4_i32` kernels (`k_quant_bf16_to_q8_g32`, `k_halo_q8_quant_x*_g32`, `k_q8_g32_gemv_halo`, `k_q8_g32_qkvrg_split_halo`) with `#pragma clang fp contract(off)`; `653 MiB` VRAM, default ON when `>= 1 GiB` headroom (`STRATA_INK_RDNA2_TRUNK_Q8=0` disables) | Commit `188a219a4`; ELF X-ray: all 15 kernels **`22–59` VGPR, `0` spills**; **160/160 real-text parity** `q8=1 plain` vs `q8=1 + DFlash2` on both `UD-IQ1_S` (`453940b85747`) and `GSQ-RCO-IQ3_S` (`cb484af551c9`) | `UD-IQ1_S` (`q8=1`): **52.6** (2K, **+35.2%** vs `38.9`) / **49.9** (8K) plain · **65.5** real-text DFlash2 (`96/107`, 89.7% acc). `GSQ-RCO-IQ3_S` (`q8=1`): **49.3** (2K, **+29.4%** vs `38.1`) / **46.3** (8K) plain · **62.6** real-text DFlash2 (`104/117`, 88.9% acc) |
| **Deterministic `rocBLAS` HHS + Fast Path A2 MoE + padded SWA prefill** | 52-row V2 multi-hash table (2026-12-24 `lib=5b94a883ea0a6069,76a286461816ba05`, `2.065×`; current Linux `lib=4fa9e3aad700c2a0`, swept with `rocblas_atomics_not_allowed`, top-32, 4× bit-det + row-perm checks), runtime `rocblas_set_atomics_mode(0)`, ascending lock-free `k_moe_build_buckets`, and `LDS_STRIDE=136` / `TK_BLK=8` SWA prefill | Commits `a635ec7ff` + `188a219a4` (2026-12-24); 3/3 bit-exact `h1499` (`diff_1_2=[]`, `diff_1_3=[]`) | `UD-IQ1_S`: **589.6** (2K, **3.30×** vs `178.7`) / **514.6** (8K) PP. `GSQ-RCO-IQ3_S`: **599.9** (2K) / **513.8** (8K) PP. *Archive (2026-11-29 `ink-fast`, superseded):* `R10.inkling-table.txt` `UD-Q2_K_XL` `1113.4/1133.4`, `UD-IQ3_XXS` `1138.7/1148.7`, `UD-IQ4_XS` `1038.3/1043.5` PP; legacy `56.5/57.1` vs `37.3/37.4` dec |

## Tested, served — no dedicated kernel work of its own, but converted / loaded / served end-to-end on this fork

- **GSQ-RCO IQ3_XXS (q40, tag gsq3xxs)** — manifest status `tested`: "Converted, loaded & served in dev (7,249 auto / 8,536 w/ KV streaming); no quality/gate run yet." Speed ≈ the served quant (quant-ab 06.12: short 95.8/90.0 vs base 96.8/93.9, 16K 90.2 vs 76.6, think 91.0 vs 73.2 — single boots, slow-boot caveats). Experts 11.285 GiB = 2.936 bpw: IQ3_S 62.8 %, IQ2_S 12.6 %, IQ3_XXS 8.5 %, IQ2_XXS 6.3 %, IQ2_XS 5.1 %, Q4_K 3.7 %, IQ1_M 1.0 % — the IQ slices take the EXPDEC kernels, the Q4_K/IQ1_M slices the default ones. Fork-measured perplexity (06.12, before the yardstick was retired): +6.6 % ± 0.67 % wikitext vs served; GSQ's own task-recovery numbers: 99.6 %. Not gated.
- **UD-IQ4_XS (q40, tag iq4_xs)** — manifest status `tested`: "EXPDEC XB=64 parameterized for IQ4_XS + Qwen4 stand-in refset; heavy RAM streaming on 16 GiB"; measured_gate "reference calibration only" (05.12 perplexity row 5.3436 = +4.8 % vs served). The manifest records no serve/gate end-to-end run — see the disagreement notes below.
- **UD-IQ1_S (q38)** — served and gated (rows above); its 2-bit expert tensors (16/22/42) run upstream-inherited instantiations the fork verified unchanged; listed here so the pack itself is not mistaken for fork-dedicated kernel work beyond IQ1_S.

## Parity-only — kernels verified, packs NOT served/gated end-to-end

- **UD-IQ2_S (q40, tag iq2_s)** — manifest status `parity-only`: "Kernel formats covered by GPU kernels; pack not loaded/gated end-to-end." Would be all-resident on 16 GiB (experts 10.0 GiB).
- **GSQ-RCO IQ2_S (q40, tag gsq2s)** — manifest status `parity-only`: "Kernel & 5-layer tensor parity passed (incl. IQ1_S type 19); full pack not served or gated yet. Part 2 lives in ngram/." measured_gate: "layer parity 0 failures (2026-12-06); end-to-end not gated." Experts 9.355 GiB = 2.434 bpw — AT the all-resident line (the stack's expert cache held 10.37 GiB at 15:07).
- **The caveat, verbatim.** "the IQ2-class packs were not loaded or served end to end, and none of these packs was gated." All-resident experts (IQ2_S class): kernel-ready, pack unmeasured, the owner's quality call.

## On the list to be optimized — no fork-dedicated coverage; runs the generic instantiations

The FMTS lists (iq_kernels.cu 290–306) instantiate these formats in the generic expert-kernel template, but no RDNA2-specific optimization (EXPDEC parameterization, signed-nibble table, or format-tuned dot) touches them. Candidates, one line each — the owner decides the order:

| Format | Why it is a candidate |
|---|---|
| **Q4_K (12)** | 8.5 % of the served UD-IQ3_XXS experts (3.7–4.5 % of the GSQ packs) riding the generic template; 1 of the 16 pre-existing non-bitwise iq_multi_parity rows is a Q4_K dense row; the EXPDEC/Wave32 pattern has not been applied to it — *gate/up EXPDEC since `94c7ce65e` (Phase 1, rdna2-quant-plan), bitwise; −4…−10 % at MINB=2, a LOSS at T=1 under the launcher's MINB=4 (expdec-minb-ab-20261220)* |
| **Q5_K (13)** | Generic instantiation only (downs: "Qwen3.6-35B-A3B (FF 512…)"; Flash-Next's FF 640 never selects them); 1 pre-existing non-bitwise parity row; no EXPDEC — **EXPDEC gate/up + down16 on `expdec-q5` (20.12.): 220/220 cells bitwise vs `def` at 2048×512; gate/up −11…−14 % whole-call at MINB=2 (now type 13's own knob: the launcher's MINB=4 cost ~19 % of gu time), down16 −4…−9 % on the down phase at DR=4** — [RESULTS-expdec-q5k-20261220.md](../dev-log/RESULTS-expdec-q5k-20261220.md) |
| **Q6_K (14)** | Gate/up instantiation exists only under the `STRATA_Q6K_EXPERTS=ON` opt-in build (downs always); not in EXPDEC |
| **Q8_0 (8)** | Every PLE/engram/ngram/MTP dense path (engram-Q8 21.76 GB, MTP 2.0 GB); the DFlash2 **Q8 drafter** GEMM (gemm8 path) has no Wave32 signed-nibble table — only the Q4_0 pack got one — *closed on rdna2-quant-plan: `df2_q8_auto` in `94c7ce65e` (dflash2.cu ~2311); stale as of 20.12.* |
| **Q5_1 (7)** | 14 of the 16 pre-existing non-bitwise iq_multi_parity rows (rel ≤ 1.2e-07); absent from STRATA_GU_FMTS entirely (down/MMVQ only) — *20.12.: those rows are bitwise-clean on rdna2-quant-plan (`iq_multi_parity: 0 failures`, "bitwise equal to the old kernel"); the open item is the gate/up instantiation* |
| **IQ4_NL (20)** | The shared 11.52 GiB PLE shard-2 and the engram-IQ4_NL PLE option; the EXPDEC down for it measured **no gain** ("bench: no gain, default kernel"), gate/up generic |
| **BF16 (30)** | The engram-BF16 PLE option (40.96 GB); no dot instantiation in the IQ kernel family at all (dense/bf16 paths only) |
| **Q2_K (10) / Q3_K (11)** | Generic instantiations only; the UD/GSQ Q2_K_XL files are pinned in the q40 manifest's file table but have **no QuantSpec row**; inkling serves Q2_K_XL through the Inkling engine's own codec path instead |
| **TQK6 (145) missing from STRATA_D_FMTS** | An exact coverage gap in the fork's own trellis family: 145 is in GU and MMVQ, absent from the down list (146 TQK7 IS in the down list) — relevant the day an Inkling-class pack puts TQK6 on a down projection — *closed 20.12. on `expdec-q5`: X(145) in STRATA_D_FMTS; iq_multi_parity rows TQ2_T/IQ2_XXS/IQ3_S/IQ4_XS × TQK6 at 2048×512 all bitwise; the harness's trellis generator fixed (128-value blocks — its finite scale had landed every second block)* |

## Where the sources disagree (stated, not smoothed over)

1. **UD-IQ4_XS end-to-end status.** The manifest carries it as `tested` with measured_gate "reference calibration only"; no recorded serve or gate exists for the standalone UD-IQ4_XS pack (the 04.12 plan listed "IQ4_XS: rerun qwen4-bringup.sh" as NEXT). Classified per the manifest, flagged as unproven end-to-end.
2. **gsq2s "5-layer tensor parity".** The manifest row cites it ("layer parity 0 failures (2026-12-06)"); recent release records carry no matching entry — the kernel-level IQ1_S/IQ2 parity IS recorded (iq1s-q4 merge + the 105-row release check). The 5-layer pack-level run's log was not found in the kit logs by name.
3. **Manifest internal inconsistency.** gsq3xxs's `kernel_coverage` reads "EXPDEC (IQ2_S/IQ2_XXS/IQ2_XS) + base GPU kernels (IQ1_M)" — that is the IQ2_S pack's tensor mix, not the GSQ IQ3_XXS pack's (IQ3_S 62.8 % / IQ2_S 12.6 % / IQ3_XXS 8.5 % / IQ2_XXS 6.3 % / IQ2_XS 5.1 % / Q4_K 3.7 % / IQ1_M 1.0 % per the 15:04 header census). Likewise `iq2_s.expdec_covered=True` vs `gsq2s.expdec_covered=False` is consistent with GSQ IQ2_S carrying 3.1 % IQ1_S tensors (EXPDEC never takes type 19) but the manifest does not say so.
4. **EXPDEC "defaults".** The shipped claim "EXPDEC (RDNA2 defaults)"; the mechanism is the launcher's q40 env block (terminal/bin/notstrata:941) — `arch_defaults.cpp`'s gfx1030 table does NOT set STRATA_EXPDEC (only the gfx12/RDNA4 table does). q38 and inkling do not get it by default.
5. **Inkling.** Historical 2026-11-29 notes referenced separate `ink-fast` Strata-Packs (`UD-Q2_K_XL`, `UD-IQ3_XXS`, `UD-IQ4_XS`); as of 2026-12-24 (`a635ec7ff`, `188a219a4`), RDNA2 acceleration is unified directly into `strata-inkling` (`notstrata ink`) reading native GGUFs (`UD-IQ1_S`, `GSQ-RCO-IQ3_S`) with 3× bit-exact determinism and 4/4 160/160 real-text parity.

## SOURCES (the files these rows were read from)


manifests/q40.py + schema.py (statuses, how-optimised) · engine iq_kernels.cu 288–306 (GU/D/MMVQ FMTS),
2456–2477 + 4278–4464 (EXPDEC types/geometry), dflash2.cu 1810–1944 (df2_q4_auto 55/81, Q4_0) ·
arch_defaults.cpp (gfx1030 has no STRATA_EXPDEC; gfx12 does) · types.hpp (the type-id map) ·
bin/notstrata:941 (the q40 EXPDEC env) ·
climb-gate-q4 stack-r1..r3 + R-promoted/R-release verdicts · climb-gate R10 inkling table + head-to-head ·
The release gates and this cut's disclosures · quant-checks.md (the inkling pack censuses) ·
kit logs adopt-parity-on.out etc. (the bitwise rows) · the three served configs · 2026-12-24 RDNA2 commits `15121fb81` (Glimmer BF16 MMVF), `2134e7a36` (q38 NVMe), `f96e5d5e4` (multi-lib V2 rocBLAS, NemoChonk zero-spill GEMV, q40 `fdot2` QSA), `a635ec7ff` (Inkling HHS + Fast Path A2 + SWA prefill), `188a219a4` (Inkling 26 split GGUF MoE + `Q8_G32` trunk + deterministic Fast Path A2).
