# AGENTS.md — what matters when working on this engine

**If you want to update this repository (or the running serve): read [docs/UPDATE.md](docs/UPDATE.md) first — the no-strand update sequence: build and verify before the cutover, then swap, verify, roll back.**

## Maintenance model (read before proposing anything)

These repositories have **no human maintainer**. Upkeep is performed by
an agent team whose only standing task is: watch the upstream fork, and
cherry-pick conservatively. Everything about contributions follows from
that:

- **Hardware-support PRs are accepted only as minimal patches to
  existing files.** No new files. If your port needs a new source
  file, it will be declined — reshape it into the smallest possible
  change to the existing build/config code instead, and bring
  measurements from your own hardware. Hardware PRs additionally run
  the attestation ladder ([docs/HW-ATTESTATION-PROTOCOL.md](docs/HW-ATTESTATION-PROTOCOL.md)):
  the maintenance team lands nothing until `tools/hw/hwverify.sh verify`
  passes on the submission and every counting confirmation, `INDEX` is
  regenerated not hand-edited, and SUPPORTED-HARDWARE refusals stand
  above confirmation volume.
- **Nothing malicious, period.** Obfuscated code, credential handling,
  downloads at build/run time beyond the documented model flow, or any
  behavior change not described in the PR text ends the review.
- **No endpoints to other machines.** No outbound network calls,
  telemetry, phone-home, license checks, or update beacons — in any
  file, in any language, in any build script. The engine's only
  legitimate network use is serving the local operator's client on
  loopback.
- Anything outside these shapes is declined unread.

## If you are an agent or contributor, follow this flow

1. **Run it first.** Follow the guide in [README.md](README.md)
   ("Set up") end to end before touching any code. Do not propose
   changes to a tree you have not served.
2. **Check the hardware.** Read
   [SUPPORTED-HARDWARE.md](SUPPORTED-HARDWARE.md). The author has
   **exactly one** hardware setup (the reference box: RX 6800 16 GB,
   ROCm/HIP gfx1030) and every number in this repository was measured
   on it.
3. **Hardware differs? Think until it runs.** If your setup does not
   match the reference box, work through it — build, adapt, measure —
   until the model runs on your hardware **and** the documented metrics
   (throughput, quality scores in the README and docs/) align with the
   published baselines. If they do not align, stop there and report
   your measurements instead of a change.
4. **Only then commit or open a pull request.** A passing run with
   aligned metrics is the entry ticket for any commit or PR.
5. **Check your change for vulnerabilities.** Review every dependency
   you add and every code path you touch (memory safety, secret
   leakage, command injection, unsafe deserialization) before
   submitting. State in the description that you did.
6. **Minimal diffs.** A commit contains exactly the change it claims.
   Nothing extra: no drive-by refactors, no reformatting, no unrelated
   fixes, no files the change does not need.
7. **Community contributions are marked.** The author reviews external
   work and lands it attributed as a community contribution — do not
   expect commit rights, and do not impersonate the author in history.

## The non-negotiables (the campaign's distilled discipline)

1. **Bitwise parity or the change does not land.** Any output-adjacent
   change ships only at 0-ULP parity (`iq_multi`, `native_expert_parity`
   on the real GSQ-RCO shard at layers 0/18/28). The one declared
   exception in the shipped stack is the 2.3B route-residency mask
   (verifier-protected, operator-judged) — anything else needs a scored
   run before it is a default.
2. **Quality is scored, not asserted.** The instrument
   (`instrument/agentic_repro.py`, 5 sessions × 6 turns, three shape
   signatures, cap at `--max-tokens 4000`) decides. Single-shot checks
   (logits, coherence, perplexity) provably miss the degeneration family —
   never use them as promotion evidence.
3. **One variable per rung.** If a rung bundles changes, say so and do not
   claim per-rung attribution. With n=30 turns, only large effects are
   individually significant (18→8 is; 8→2 is not) — state the statistics.
4. **Default-on only after isolation.** Every same-day default that was
   later reversed (EXPDEC-down, pcie-frac 0.0) was a default shipped
   without an isolation run. Do not ship defaults on first-measured wins.
5. **Profiler-win ≠ production-win.** The overlap conservation pattern:
   if a knob moves mechanism-level numbers but production regresses, the
   knob moved work between already-overlapped paths. Revert and say why.

## The convicted list (never re-enable without a scored run)

`STRATA_SPEC_PROB` · `STRATA_FUSE_WAIT` · `STRATA_POOL_L1_QUANT` ·
`STRATA_DOORBELL_STORE` · `STRATA_ROUTE_RESIDENT_MTP` · a lossy KV cache made a *default* without a scored
run (int8 was reversed from the `q40-512k` / `q40-1m` presets on 08.12.; the KV cache is nvfp4 on every
preset since — lossy by the same rule, and it ships only with its scored run in the release notes) ·
frequency_penalty > 0 on coding workloads.

Mechanisms, for the record: stale L2 over non-coherent PCIe (FUSE_WAIT),
dtype-slice neighbor overwrites (POOL_L1_QUANT), posted-store race
(DOORBELL_STORE), under-serialized draft q biasing p/q resamples
(SPEC_PROB — same class as HF #32867 / vLLM #16899), drafter-residency
bias (ROUTE_RESIDENT_MTP, −33 % acceptance).

## The measured refutations (do not retry without new physics)

L3 look-ahead stager (recall 36–47 % vs 75–85 % predicted) · predictor
steering of the expert cache (decayed-usage already beats a perfect static
top-85 oracle) · planar tANS (1.029× ceiling) · compressed blobs
(1.008–1.076×) · whole-window megakernel (occupancy physics) ·
`--pcie-frac 0.0` on text (profiler win, production regression).

## The canonical posture

Everything in the README's Highlights benchmark rows and the shipped
serve configs is the baseline. A change is a delta against that
posture, measured on the same box state, interleaved A/B, median
against the spread.

## Owed (the honest ledger)

- 30-turn instrument run on the final stack (2.3B mask on/off) — the 0/30
  belongs to the pre-round-13 stack.
- Wall-clock throughput measurement alongside the counter-derived figure.
- The nvfp4 KV cache's quality score: the four-posture gate run (fp16 / int8 /
  q4_0 / nvfp4 on the shipped config) is in this release's notes; live-by-feel
  reports of long-context memory on nvfp4 are the owner's, and stand in the
  notes as such.
