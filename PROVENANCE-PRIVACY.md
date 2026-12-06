# Provenance and privacy

What this repository is, where it came from, and what was deliberately
changed before this import.

## Source

| | |
|---|---|
| Engine | strata, branch `x3d-gfx1030`, commit `ed5870d9` (2026-11-06; import 1: `aea03503` 2026-10-24, import 2: `03d85e8a` 2026-11-05) |
| Imported | working tree, source only — build directories (`.git`, `build-*`, `.venv`), model shards (`*.gguf`), logs, traces and caches are excluded |
| History | **intentionally not published.** The upstream history contains ~2,500 commits of platform work by many authors plus the private tuning campaign; this release starts a fresh history at the audited state. Commit hashes cited in the companion paper refer to the original branch, not to this repository. |
| License | inherited from upstream (`LICENSE`, unchanged). Upstream README/agent docs preserved as `README-upstream.md` / `AGENTS-upstream.md`. |
| Re-cut | strata mainline tag v0.2.23 (4560d0379, 2026-11-27) + the notstrata-dev series, branch `notstrata-dev`, commit `c18991f9e` (2026-12-06); imported source-only, the policy below applied |
| Re-cut | strata mainline tag v0.2.23 (4560d0379, 2026-11-27) + the inkling2-rdna2 series, branch `inkling2-rdna2`, commit `60b026829` (2026-12-05); imported source-only, the policy below applied |
| Re-cut | strata mainline tag v0.2.23 (4560d0379, 2026-11-27) + the inkling2-rdna2 series, branch `inkling2-rdna2-climb`, commit `73b291e84` (2026-11-29); imported source-only, the policy below applied |
| Re-cut | strata mainline tag v0.2.23 (4560d0379, 2026-11-27) + the inkling2-rdna2 series, branch `inkling2-rdna2-climb`, commit `4fa0548fe` (2026-11-29); imported source-only, the policy below applied |

## Content changes made for this import

1. **Serving configs templated** (`serve/*.json`): absolute local model
   paths replaced with `./models/`-style placeholders — point them at your
   shard directory.
2. **Instrument and builder relocated in-tree**: `instrument/agentic_repro.py`
   (the scored 30-turn instrument) and `q4_sweetspot_build.py` (the Q4
   hybrid builder) previously lived outside the engine tree; both were
   path-sanitized (model/volume prefixes → relative placeholders).
3. **No other source changes.** The engine sources scanned clean for
   local filesystem paths before import (0 hits).

## Second import (2026-11-05): the v5 mixed gate/up quant support

Synced from the same branch at `03d85e8a`: the native_experts.txt v5
mixed gate/up layer support (two per-role 640-row products through the
pointer-table MMQ; the IQ2_S/IQ2_XXS pair of unsloth's UD 3.1 dynamic
quant), the expert-pool mixed-rows buffer fix, the HIP pointer-table MMQ
enablement, the rocBLAS 7.2.4 tuning table (tools/hip/), and the parity
harness extension covering the mixed-pair shapes
(tests/hip/prefill_mmq_parity.cpp).

34 files synced; the private campaign evidence (UPSTREAM-REVIEW/,
CHERRY-PICK-ASSESSMENT.md) and the pack submodule pointer were
deliberately excluded, as before.  The engine sources re-scanned clean
for local filesystem paths after the sync (0 hits).

## Third import (2026-11-06): the UD 3.1 homogenized-shard rung

Synced at `ed5870d9` (the spec-residency decoupling and the
diagnostic-only `STRATA_DIAG_NO_SPEC` knob). Release-side work in the
same pass: the downloads/artifacts guide with per-file SHA256s (the
homogenized UD shard 2, both engram options, the MTP drafter, vision
projectors), the overthinking-penalty table
(`data/overthinking-logit-bias-qwen3.8.json`), the AGENTS.md
contribution contract and maintenance model, and the corrected build
flags in the README (found by an actual fresh-clone build).

## Re-import and fresh-history procedure (no human maintainer; agents rebuild this repo)

This repository is **rebuilt, not maintained forward**. An agent
following these four steps reproduces it from scratch. No scripts are
required — git and the verified links in the README are enough.

1. **Sync the source from the dev fork** (the fork keeps its full dev
   history on the operator's machine; this repo never pulls from it).
   Copy the fork's tracked trees (`src/ include/ cmake/ tools/ serve/
   bench/ docs/ data/ metal/ sycl/ ref/ instrument/` plus top-level
   build/project files) over this working tree, **preserving the
   release-authored files**: `README*.md`, `AGENTS*.md`,
   `PROVENANCE-PRIVACY.md`, `SECURITY.md`, `SUPPORTED-HARDWARE.md`,
   the `serve/*.json` configs, and `data/*.json`/`*.bin` release
   artifacts. Record the fork commit in the Source table above.
2. **Verify before the reset**: fresh-clone build in a temp directory
   following the README's exact commands (must compile); leak scan
   (no operator-absolute paths in tracked text); every download link
   in the README resolves (HTTP 200).
3. **Squash to a fresh single-commit history**:
   ```bash
   git checkout --orphan release-fresh
   git add -A
   git commit -m "NoTensorStrata: source-only release import of the x3d-gfx1030 fork @ <fork-sha> (<date>)"
   git branch -M release-fresh main
   git reflog expire --expire=now --all
   git gc --prune=now --aggressive
   ```
4. **Verify the result**: `git log --oneline` shows exactly one commit
   authored by the publish identity; a fresh `git clone` of the repo
   directory works; `git status` is clean; the tree diff against the
   pre-reset working tree is empty.

## Known content that references people/handles

Community benchmark documents in `docs/` credit contributors by their
public handles (including the benchmark contributors themselves). These
are the same attributions the upstream project publishes and were left
intact deliberately. If you fork this and want them anonymized, that is
your edit to make — attribution removal should be a conscious decision,
not a default.

## What is NOT here (ships separately)

- The model GGUF shards and the FP8 PLE sidecar (public Hugging Face
  release; hashes published alongside).
- The per-campaign evidence bundles (15 numbered correspondence rounds)
  and the companion audits — these ship in this repository's `docs/` tree
  in a later pass after a dedicated privacy review, as announced in the
  companion paper.

## Re-cut 20261130: upstream v0.2.23 + the inkling2-rdna2 series (the Source table's Re-cut row)

- Upstream: tag v0.2.23 (4560d0379, 2026-11-27) - the mainline the dev fork was climbed onto, rung by rung, every rung gated on the reference box (RX 6800 / gfx1030, Ryzen 7 5800X3D). Upstream's own 10 commits after the tag are not in this import.
- The fork's series: inkling2-rdna2 @ 4fa0548fe (the gfx1030 / x3d specialization: the Inkling-2 engine, the MMQ prompt path carried after upstream removed it in 0.2.16, the fused kernels, the launcher).
- This import: source-only, the fork's working history not published (as this document requires); the release's own files kept (the preserve list of the procedure: README*.md incl. the translations, AGENTS*.md, SECURITY.md, SUPPORTED-HARDWARE.md, hardware/, instrument/, data artifacts, serve configs) with the content changes below.
- Re-cut 20261203 (the adaptive-depth posture): engine sources = inkling2-rdna2 @ af584f1d4 (tag inkling2-rdna2-v0.2.23-20261203), gated green on the reference box (decode 68.2 / 59.2 / 59.9 tok/s short / 16K / 72K, prefill 634 / 641 / 666 / 667, quality gates PASS). Release-authored edits of this cut: the ud posture in `terminal/serve/strata-swift15-ud.json` (`--spec 6`, `--mtp-draft-vocab data/draft_vocab_latin.bin`, the four-switch env block), the same four exports in the launcher, the README's posture block and the 2026-12-03 section. The `data/draft_vocab_latin.bin` head comes from the imported tree.
- Disclosed: upstream does not test RDNA2 and ships no rocBLAS tuning table for it; the speed figures in this tree were measured on the reference box only.
- Engine binaries of this tree: terminal/build-x3d/strata and terminal/build-x3d/src/inkling2/strata-inkling
  (upstream's Inkling-2 engine, what `notstrata ink` runs), built with the README's build block; strata sha256
  1ca667e7ccb0098620c17562f72dc938e4a18c5b9a1d98150fd051ec78c01f29. That hash identifies the gated build in
  the gate's worktree; a build in any other path embeds that path (source paths in the binary) and hashes
  differently - the code is the same.

### Content changes made for this re-cut (this document's rules)

1. **Serving configs templated**: the two Inkling-2-Mini configs (terminal/serve/strata-inkling-2-mini.json, strata-inkling-2-mini-upstream.json) carry `./models/` placeholders instead of the operator's model and pack paths (the launcher sets --native / --pack from the selected model).
2. **The launcher's pack-root default** (STRATA_INKLING_PACKS) is a placeholder under the tree: `ink-fast` (the fork's engine) needs it set; `ink` (upstream's engine) reads the GGUF directly.
3. **Converter docstrings** (tools/convert/inkling2_*.py): example paths templated.
4. **README build blocks** are the 0.2.16 layout's commands (cd terminal; cmake -S ../engine); they reproduce the binaries above (verified: the same sha256 from the README's options alone).
5. **Excluded as this document requires**: the fork's working notes and gate evidence (docs/inkling2-rdna2/), UPSTREAM-REVIEW/, CHERRY-PICK-ASSESSMENT.md, the campaign tooling (terminal/tools/inkling2-perf/).
6. **Leak scan**: 0 operator-absolute paths in the tracked text (upstream's own published strings under /home/<other-users> in its community bench logs and app defaults are left intact, like the attributions).
7. **Scope of this release (the owner's "not fully tested" rule, 30.11.)**: vision is not in the release - `notstrata vision` answers "not in this release" and the two vision serve configs are not shipped (the vision path is untested on the 0.2.16 reader tower); batched serving was gated before shipping (Inkling-2-Mini 2 slots: 58.0 / 58.9 t/s concurrent, 12.4 GiB; UD 3.1 at 32K context: 17.5 / 18.5 t/s per request, 14.1 GiB); upstream's other-model serve configs ship unvalidated on the reference box; the README's "What is not in this release" section says all of this.
9. **The vendored manifest** (`engine/third_party/strata-ggml/UPSTREAM.md`): 34 rows added for the ggml-cuda files the fork's MMQ path brought into the vendored tree (the MMQ headers, the rdna2/3/4/5 configs, the template instances, the vendor shims) - all verbatim copies of the pinned llama.cpp commit, `upstream` rows; upstream's `check_vendored` (its Docs CI) failed on them after the first push.
10. **README rewritten to this release** (30.11., the owner's review: "the readme is not up to date ... swift is not the primary target ... the mtp acceptance and the prefill also doesn't look up to date"): Qwen3.8-Flash-Next first; the measured numbers of this release's gate (prefill 630 / 639 / 658 / 659 tok/s, decode 52.0 / 52.7 tok/s with MTP drafting, MTP drafts accepted 85.5 % on the gate's texts and 75.8 % over 2.09 M generated tokens of real use - the engine's own "drafts accepted N of M" counters, VRAM 15.3 GiB peak); the Inkling-2 engines' numbers; the 0.2.16 paths; the 06.11. claims (46-50 / 224.5 tok/s, 55 % acceptance, 69-76 / 225-352 tok/s) removed; a wrong statement of the first re-cut ("MTP drafting on the UD 3.1 shards: not applicable" - that finding belongs to llama.cpp's draft-mtp, not to this engine's separate drafter pack) corrected.
8. **The release-vs-dev parity** (the re-cut gate on the restarted box, 30.11.): ud prefill 630.4 / 639.4 / 657.6 / 658.6, decode short 52.0, 16K ctx 52.7; our Inkling engine 56.8 / 545.0 / 509.9 and the six-cell table 1117 / 1127 / 1138 / 1145 / 1020 / 1048; upstream's engine 38.6 / 184.0 / 178.1 - 18 of 18 rows within -2.7..+0.2 % of the dev tree's own gate.

## Re-cut 20261203: upstream v0.2.23 + the inkling2-rdna2 series (the Source table's Re-cut row)

- Upstream: tag v0.2.23 (4560d0379, 2026-11-27) - the mainline the dev fork was climbed onto, rung by rung, every rung gated on the reference box (RX 6800 / gfx1030, Ryzen 7 5800X3D). Upstream's own 10 commits after the tag are not in this import.
- The fork's series: inkling2-rdna2 @ 73b291e84 (the gfx1030 / x3d specialization: the Inkling-2 engine, the MMQ prompt path carried after upstream removed it in 0.2.16, the fused kernels, the launcher).
- This import: source-only, the fork's working history not published (as this document requires); the release's own files kept (the preserve list of the procedure: README*.md incl. the translations, AGENTS*.md, SECURITY.md, SUPPORTED-HARDWARE.md, hardware/, instrument/, data artifacts, serve configs) with the content changes below.
- Disclosed: upstream does not test RDNA2 and ships no rocBLAS tuning table for it; the speed figures in this tree were measured on the reference box only.
- Engine binaries of this tree: terminal/build-x3d/strata and terminal/build-x3d/src/inkling2/strata-inkling (upstream's Inkling-2 engine, what `notstrata ink` runs), built with the README's build block; strata sha256 2b1daf318af8ba765694d528a8fd6eda72189cf2ca6deb4548c4f76bd1716e5e.

### Content changes made for this re-cut (this document's rules)

1. **Serving configs templated**: the two Inkling-2-Mini configs (terminal/serve/strata-inkling-2-mini.json, strata-inkling-2-mini-upstream.json) carry `./models/` placeholders instead of the operator's model and pack paths (the launcher sets --native / --pack from the selected model).
2. **The launcher's pack-root default** (STRATA_INKLING_PACKS) is a placeholder under the tree: `ink-fast` (the fork's engine) needs it set; `ink` (upstream's engine) reads the GGUF directly.
3. **Converter docstrings** (tools/convert/inkling2_*.py): example paths templated.
4. **README build blocks** are the 0.2.16 layout's commands (cd terminal; cmake -S ../engine); they reproduce the binaries above (verified: the same sha256 from the README's options alone).
5. **Excluded as this document requires**: the fork's working notes and gate evidence (docs/qwen38-rdna2/), UPSTREAM-REVIEW/, CHERRY-PICK-ASSESSMENT.md, the campaign tooling (terminal/tools/inkling2-perf/).
6. **Leak scan**: 0 operator-absolute paths in the tracked text (upstream's own published strings under /home/<other-users> in its community bench logs and app defaults are left intact, like the attributions).

## Re-cut 20261205: upstream v0.2.23 + the inkling2-rdna2 series (the Source table's Re-cut row)

- Upstream: tag v0.2.23 (4560d0379, 2026-11-27) - the mainline the dev fork was climbed onto, rung by rung, every rung gated on the reference box (RX 6800 / gfx1030, Ryzen 7 5800X3D). Upstream's own 10 commits after the tag are not in this import.
- The fork's series: inkling2-rdna2 @ 60b026829 (2026-12-05; the gfx1030 / x3d specialization: the Inkling-2 engine, the MMQ prompt path carried after upstream removed it in 0.2.16, the fused kernels, the launcher; Qwen4-35B-A3B's engine build of its own (the q4_lite geometry) and the picture reader tower since 12-04).
- This import: source-only, the fork's working history not published (as this document requires); the release's own files kept (the preserve list of the procedure: README*.md incl. the translations, AGENTS*.md, SECURITY.md, SUPPORTED-HARDWARE.md, hardware/, instrument/, data artifacts, serve configs) with the content changes below.
- Disclosed: upstream does not test RDNA2 and ships no rocBLAS tuning table for it; the speed figures in this tree were measured on the reference box only.
- Engine binaries of this tree: terminal/build-x3d/strata (Flash-Next: what `notstrata`, `notstrata q38` and the gate run) and terminal/build-x3d/src/inkling2/strata-inkling (upstream's Inkling-2 engine, what `notstrata ink` runs), built with the README's build block; strata sha256 d202d6eea2faa278fcdc34e7f3857989476218929d06a19fe3c362df1abe58f7. Built from the same sources with the README's blocks, and not gated by the re-cut's own gate: Qwen4-35B-A3B's engine terminal/build-x3d-q4/strata (`notstrata build-q4`: the block plus `-DSTRATA_GEOMETRY=q4_lite`) and the picture reader terminal/build-vision/bin/strata-vision (`notstrata`'s vision offload; CPU-side, zero VRAM).

### Content changes made for this re-cut (this document's rules)

1. **Serving configs templated**: the two Inkling-2-Mini configs (terminal/serve/strata-inkling-2-mini.json, strata-inkling-2-mini-upstream.json) carry `./models/` placeholders instead of the operator's model and pack paths (the launcher sets --native / --pack from the selected model).
2. **The launcher's pack-root default** (STRATA_INKLING_PACKS) is a placeholder under the tree: `ink-fast` (the fork's engine) needs it set; `ink` (upstream's engine) reads the GGUF directly.
3. **Converter docstrings** (tools/convert/inkling2_*.py): example paths templated.
4. **README build blocks** are the 0.2.16 layout's commands (cd terminal; cmake -S ../engine); they reproduce the binaries above (verified: the same sha256 from the README's options alone).
5. **Excluded as this document requires**: the fork's working notes and gate evidence (docs/qwen38-rdna2/), UPSTREAM-REVIEW/, CHERRY-PICK-ASSESSMENT.md, the campaign tooling (terminal/tools/perf/).
6. **Leak scan**: 0 operator-absolute paths in the tracked text (upstream's own published strings under /home/<other-users> in its community bench logs and app defaults are left intact, like the attributions).
7. **Vision ships** (the owner's decision of 2026-12-05; it withdraws the 30.11. scope rule of the two earlier cuts): the picture reader tower (`terminal/tools/vision` → `build-vision/bin/strata-vision`, CPU-side, zero VRAM) is part of the release, and the launcher attaches it by default for `notstrata`, `notstrata q38` and `notstrata q40` (`no-vision` starts without it, `vision` forces it).
8. **README rewritten to this release** (05.12., the owner's review): a linked table of contents with Qwen4-35B-A3B first and its section before the Flash-Next one; the vision sections; the two extra build blocks; Flash-Next's real-traffic decode band corrected to 48–57 tok/s; the build note corrected (nothing is downloaded at build time — ggml, the picture reader's llama.cpp sources and the Python gguf are vendored at the pin); the 2026-12-05 release notes; `notstrata ud` documented as deprecated.
9. **This tree's own gates on the reference box** (2026-12-05, the re-cut's worktree, built with the README's blocks):
   - Qwen4-35B-A3B (UD-IQ3_XXS; the gate's protocol at 100K context; engine `terminal/build-x3d-q4/strata`): prefill 1570.2 / 2032.0 / 2021.5 / 1990.7 tok/s; decode 94.8 tok/s short (the row's five rounds 80.1–99.1), 89.1 tok/s at 16K context, 77.7 tok/s at 72K (best of 3); quality gates PASS; VRAM peak 15.32 GiB; 0 ms of GPU eviction. From the launcher: both test pictures read correctly through the CPU-side reader (`notstrata q40`); short decode 105.8 tok/s.
   - Qwen3.8-Flash-Next (UD-IQ1_S; engine `terminal/build-x3d/strata`): prefill 616.9 / 637.1 / 658.5 / 666.7 tok/s; decode 50.6 tok/s short, 51.2 at 16K, 42.8 at 72K (best of 3); quality gates PASS; VRAM peak 14.89 GiB — measured under memory pressure (the verdict records 19 s of GPU eviction at the engine's start and 2 GB swapped in and out). Parity with the dev tree's own gate of the same day: 14 of 18 rows within −5 %, four rows 0.2–1.9 % under that line; the Flash-Next engine is unchanged since 12-03. From the launcher on a quiet box: both test pictures read correctly (`notstrata q38`); short decode 61.4 tok/s.
   - Inkling-2-Mini (a regression check only — no Inkling work in this cut): the fork's engine 55.2 tok/s decode and 526 / 494 tok/s prefill, upstream's 37.9 tok/s and 184 / 172; the six-cell table 935–1142 tok/s; PASS on the floors.

## Re-cut 20261206: upstream v0.2.23 + the notstrata-dev series (the Source table's Re-cut row)

- Upstream: tag v0.2.23 (4560d0379, 2026-11-27) - the mainline the dev fork was climbed onto, rung by rung, every rung gated on the reference box (RX 6800 / gfx1030, Ryzen 7 5800X3D). Upstream's own 10 commits after the tag are not in this import.
- The fork's series: notstrata-dev @ c18991f9e (2026-12-06; the gfx1030 / x3d specialization: the Inkling-2 engine, the MMQ prompt path carried after upstream removed it in 0.2.16, the fused kernels, the launcher; Qwen4-35B-A3B's engine build of its own (the q4_lite geometry) and the picture reader tower since 12-04).
- This import: source-only, the fork's working history not published (as this document requires); the release's own files kept (the preserve list of the procedure: README*.md incl. the translations, AGENTS*.md, SECURITY.md, SUPPORTED-HARDWARE.md, hardware/, instrument/, data artifacts, serve configs) with the content changes below.
- Disclosed: upstream does not test RDNA2 and ships no rocBLAS tuning table for it; the speed figures in this tree were measured on the reference box only.
- Engine binaries of this tree: terminal/build-x3d/strata (Flash-Next: what `notstrata`, `notstrata q38` and the gate run) and terminal/build-x3d/src/inkling2/strata-inkling (upstream's Inkling-2 engine, what `notstrata ink` runs), built with the README's build block; strata sha256 1cbd5f4d18251d4bb9a9c98bf5f1fb78f6472d4fd57b9097307d22054700bad1. Built from the same sources with the README's blocks, and not gated by the re-cut's own gate: Qwen4-35B-A3B's engine terminal/build-x3d-q4/strata (`notstrata build-q4`: the block plus `-DSTRATA_GEOMETRY=q4_lite`) and the picture reader terminal/build-vision/bin/strata-vision (`notstrata`'s vision offload; CPU-side, zero VRAM).

### Content changes made for this re-cut (this document's rules)

1. **Serving configs templated**: the two Inkling-2-Mini configs (terminal/serve/strata-inkling-2-mini.json, strata-inkling-2-mini-upstream.json) carry `./models/` placeholders instead of the operator's model and pack paths (the launcher sets --native / --pack from the selected model).
2. **The launcher's pack-root default** (STRATA_INKLING_PACKS) is a placeholder under the tree: `ink-fast` (the fork's engine) needs it set; `ink` (upstream's engine) reads the GGUF directly.
3. **Converter docstrings** (tools/convert/inkling2_*.py): example paths templated.
4. **README build blocks** are the 0.2.16 layout's commands (cd terminal; cmake -S ../engine); they reproduce the binaries above (verified: the same sha256 from the README's options alone).
5. **Excluded as this document requires**: the fork's working notes and gate evidence (docs/qwen38-rdna2/), UPSTREAM-REVIEW/, CHERRY-PICK-ASSESSMENT.md, the campaign tooling (terminal/tools/perf/).
6. **Leak scan**: 0 operator-absolute paths in the tracked text (upstream's own published strings under /home/<other-users> in its community bench logs and app defaults are left intact, like the attributions).
