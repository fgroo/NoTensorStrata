# Optimized quants — what has RDNA2 kernels, and what is next

Every row carries its evidence: the parity harness and row counts, or the gate date and its verdict file.
Nothing below is a promise — the "to be optimized" list is the owner's to order, and a quant ships only when
the output is proven unchanged and the speed is measured. Where the sources disagree, this page says so.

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

### q38 / qwen38fn (Flash-Next, 2560 × 640; served pack UD-IQ1_S)

| Formats | What the kernels are | Verification | Speed evidence |
|---|---|---|---|
| **IQ1_S (19)** dense side (+ IQ2_XXS(16)/IQ2_S(22) gate-up experts, Q2_0(42) downs on inherited instantiations) | The pack census (27.11, native_experts.txt): all 48 layers d_type 42, gate/up 16 ×35 / 22 ×13, zero type 8/20/40 — the expert dispatch unchanged by the fork's default flips; IQ1_S tensors ride the iq1s-q4 kernels above | Served and **gated**: release gate 12-05 (UD-IQ1_S): prefill 616.9 / 637.1 / 658.5 / 666.7 tok/s, decode 50.6 short / 51.2 @16K / 42.8 @72K, quality gates PASS, VRAM 14.89 GiB (measured under memory pressure, 19 s eviction at start); release-tree gate 12-06: prefill 636–640 / 626–670 / 685–702 / 679–702, decode 47.5–50.6 @16K, 43.3–43.8 @72K, parity table within −5 % of dev's rows | The fork's EXPDEC supports this geometry (2560×640 gate/up, types 16/17/18/21/22/23) and is bitwise-proven there, but is **not default-on for q38** (the launcher env block is q40-only; the gfx1030 defaults table does not set it). Upstream's claim where it runs: 11–23 % off gate/up decode at T=1..4 — an enablement candidate, not a shipped default |

### inkling (Inkling-2-Mini; config today: UD-Q2_K_XL + the dflash2-q4 drafter)

**Status caveat first:** the model was **retired from the box on 06.12** ("i moved the inkling model, because its gotten replaced by qwen4 fully") and the 2026-12-06 release cut **explicitly did not gate it**; the rows below are the last certified evidence (29.11).

| Formats | What the kernels are | Verification | Speed evidence |
|---|---|---|---|
| Q2_K(10)-class, IQ3_XXS(18)-class, IQ4_XS(23) expert packs + NVFP4(40) / Q2_0(42) / IQ4_NL(20) downs; the fork's trellis types 144–149 instantiated in the IQ kernel family | The Inkling-2 engine's own RDNA2 codecs (engine/src/inkling2/hip/, 24 files incl. ink_hip_rdna2_gemm.hip.h) + the fork expert-kernel campaign: Q8_0-down grouped form (value-proven bit-exact, 0/37,748,736 diffs), d_type-20 down admission, NVFP4 dispatch (STRATA_HIP_NVFP4_LEAN/TAIL), Q5_0 fix 369db3cfe (moe2 IQ4_XS 7e-2 → 3e-7 exact) | The certified six-cell table (R10.inkling-table.txt, 29.11, with checksums): UD-Q2_K_XL 1113.4/1133.4, UD-IQ3_XXS 1138.7/1148.7, UD-IQ4_XS 1038.3/1043.5 tok/s prefill, all PASS against −5 % floors; head-to-head vs upstream's strata-inkling: fork 56.5/57.1 vs 37.3/37.4 tok/s decode, 548/513 vs 184/179 prefill (upstream ran without a drafter it could load — handicap stated) | Per-quant census of the pack files: UD-IQ3_XXS.gguf is NOT NVFP4-free — NVFP4 is its largest single type (20 tensors, 32.8 %, the ffn_down of blocks 0–19), downs IQ4_NL blocks 20–23, gate/up IQ3_XXS in 13/24 blocks; Root-UD-Q2_K_XL carries 12 Q2_0 ffn_down tensors (blocks 0–4, 6, 12–14, 21–23) |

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
| **Q4_K (12)** | 8.5 % of the served UD-IQ3_XXS experts (3.7–4.5 % of the GSQ packs) riding the generic template; 1 of the 16 pre-existing non-bitwise iq_multi_parity rows is a Q4_K dense row; the EXPDEC/Wave32 pattern has not been applied to it |
| **Q5_K (13)** | Generic instantiation only (downs: "Qwen3.6-35B-A3B (FF 512…)"; Flash-Next's FF 640 never selects them); 1 pre-existing non-bitwise parity row; no EXPDEC |
| **Q6_K (14)** | Gate/up instantiation exists only under the `STRATA_Q6K_EXPERTS=ON` opt-in build (downs always); not in EXPDEC |
| **Q8_0 (8)** | Every PLE/engram/ngram/MTP dense path (engram-Q8 21.76 GB, MTP 2.0 GB); the DFlash2 **Q8 drafter** GEMM (gemm8 path) has no Wave32 signed-nibble table — only the Q4_0 pack got one |
| **Q5_1 (7)** | 14 of the 16 pre-existing non-bitwise iq_multi_parity rows (rel ≤ 1.2e-07); absent from STRATA_GU_FMTS entirely (down/MMVQ only) |
| **IQ4_NL (20)** | The shared 11.52 GiB PLE shard-2 and the engram-IQ4_NL PLE option; the EXPDEC down for it measured **no gain** ("bench: no gain, default kernel"), gate/up generic |
| **BF16 (30)** | The engram-BF16 PLE option (40.96 GB); no dot instantiation in the IQ kernel family at all (dense/bf16 paths only) |
| **Q2_K (10) / Q3_K (11)** | Generic instantiations only; the UD/GSQ Q2_K_XL files are pinned in the q40 manifest's file table but have **no QuantSpec row**; inkling serves Q2_K_XL through the Inkling engine's own codec path instead |
| **TQK6 (145) missing from STRATA_D_FMTS** | An exact coverage gap in the fork's own trellis family: 145 is in GU and MMVQ, absent from the down list (146 TQK7 IS in the down list) — relevant the day an Inkling-class pack puts TQK6 on a down projection |

## Where the sources disagree (stated, not smoothed over)

1. **UD-IQ4_XS end-to-end status.** The manifest carries it as `tested` with measured_gate "reference calibration only"; no SESSION-HANDOFF block records a serve or gate of the standalone UD-IQ4_XS pack (the 04.12 plan listed "IQ4_XS: rerun qwen4-bringup.sh" as NEXT). Classified per the manifest, flagged as unproven end-to-end.
2. **gsq2s "5-layer tensor parity".** The manifest row cites it ("layer parity 0 failures (2026-12-06)"); SESSION-HANDOFF's newest blocks carry no matching record — the kernel-level IQ1_S/IQ2 parity IS recorded (iq1s-q4 merge + the 105-row release check). The 5-layer pack-level run's log was not found in the kit logs by name.
3. **Manifest internal inconsistency.** gsq3xxs's `kernel_coverage` reads "EXPDEC (IQ2_S/IQ2_XXS/IQ2_XS) + base GPU kernels (IQ1_M)" — that is the IQ2_S pack's tensor mix, not the GSQ IQ3_XXS pack's (IQ3_S 62.8 % / IQ2_S 12.6 % / IQ3_XXS 8.5 % / IQ2_XXS 6.3 % / IQ2_XS 5.1 % / Q4_K 3.7 % / IQ1_M 1.0 % per the 15:04 header census). Likewise `iq2_s.expdec_covered=True` vs `gsq2s.expdec_covered=False` is consistent with GSQ IQ2_S carrying 3.1 % IQ1_S tensors (EXPDEC never takes type 19) but the manifest does not say so.
4. **EXPDEC "defaults".** The shipped claim "EXPDEC (RDNA2 defaults)"; the mechanism is the launcher's q40 env block (terminal/bin/notstrata:941) — `arch_defaults.cpp`'s gfx1030 table does NOT set STRATA_EXPDEC (only the gfx12/RDNA4 table does). q38 and inkling do not get it by default.
5. **Inkling.** Served config says UD-Q2_K_XL; the deepest pack census (quant-checks.md) audited UD-IQ3_XXS; the R10 certified table covers all three pack variants. The model is retired from the box and was not gated in the 12-06 cut.

## SOURCES (the files these rows were read from)


manifests/q40.py + schema.py (statuses, how-optimised) · engine iq_kernels.cu 288–306 (GU/D/MMVQ FMTS),
2456–2477 + 4278–4464 (EXPDEC types/geometry), dflash2.cu 1810–1944 (df2_q4_auto 55/81, Q4_0) ·
arch_defaults.cpp (gfx1030 has no STRATA_EXPDEC; gfx12 does) · types.hpp (the type-id map) ·
bin/notstrata:941 (the q40 EXPDEC env) · SESSION-HANDOFF + AGENTS.md (the verification and owed lines) ·
climb-gate-q4 stack-r1..r3 + R-promoted/R-release verdicts · climb-gate R10 inkling table + head-to-head ·
The release gates and this cut's disclosures · quant-checks.md (the inkling pack censuses) ·
kit logs adopt-parity-on.out etc. (the bitwise rows) · the three served configs.
