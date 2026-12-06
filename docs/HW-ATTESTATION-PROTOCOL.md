# Hardware attestation protocol (P-v1)

Adopted (operator-reviewed; the class constants, tolerances, N=3 and the
wordlist pin are locked for P-v1). It specifies the signed-evidence system
under `hardware/`
for community hardware-support PRs: bash + openssl only, fully offline
verification, the git tree is the ledger, no central database, the PR author
is never a required trust point.

## 1. Scope and non-goals

A hardware PR (minimal engine patch per [AGENTS.md](../AGENTS.md)) carries a
signed evidence bundle from `tools/hw/hwprobe.sh`; independent machines of
the same hardware class re-run the same challenge-derived benchmark and file
confirmation bundles; trust comes from peer confirmation across distinct
machine keys, never one party. Out of scope: kernel/TPM attestation,
forensics, proving *which physical box* rather than *which hardware class,
honestly measured* produced a result.

## 2. Threat model (honest)

Userspace attestation is forgery-**resistant**, not forgery-**proof**.
Prevented by the design:

- **Replay / number portability.** Benchmark parameters derive from a
  challenge binding PR bytes + ledger state + class (§4); reuse of a bundle
  elsewhere fails the challenge re-computation (exit 13).
- **Copy-pasted numbers.** The signature covers exact bundle bytes (§3);
  timings are 7 raw samples with recomputable medians checked against the
  class band (§5); identical samples are flagged.
- **Casual lying.** An unsupported claim cannot enter the ladder: it needs a
  signed bundle a peer machine with a distinct key can reproduce.

Not prevented: a determined adversary simulating the whole local stack
(shimmed `rocminfo`/sysfs, intercepted benchmark, synthesized timings).
Faking one field is cheap; faking it *in consensus* with a seeded 7-run
distribution that independent machines reproduce is the imposed cost. Such
adversaries are met by N distinct-key confirmations and flags (§9) — state
this in every review.

## 3. Keys and signatures

Per-machine ed25519 keypair; the private key never leaves the machine.

```bash
openssl genpkey -algorithm ED25519 -out machine.key          # keep offline
openssl pkey -in machine.key -pubout -out machine.pub
openssl pkeyutl -sign -inkey machine.key -rawin -in bundle.json -out bundle.sig
openssl pkeyutl -verify -pubin -inkey machine.pub -rawin -in bundle.json -sigfile bundle.sig
key_fp = first 32 hex chars of sha256(machine.pub in DER form)
machine_fp = first 32 hex chars of sha256 over newline-joined, lowercased:
             gpu_marketing_name, gfx, cu, vram_bytes, cpu_model, ram_bytes
```

The signature covers the **exact bytes** of `bundle.json` — no
canonicalization step exists. `key_fp`/`pub.pem` ship with the first bundle;
the first key seen for a `machine_fp` is recorded (`first-seen-key`); binding
a known `machine_fp` to a new `key_fp` is the `rebind` flag — surfaced,
never silent. GitHub identity is **optional and self-claimed**
(`bundle.github` signed by the machine key); ownership proof — a gist
carrying the key fingerprint — is out-of-band, checked by reviewers outside
these tools. Multiple key_fps on one handle form one `key-cluster` flag, not
one trust unit.

## 4. Challenge and parameter derivation

The challenge is per (PR bytes, ledger state, class) — identical for every
machine validating that PR **at the same ledger commit** (each confirmer
derives the challenge at its own HEAD when it probes; bands compare medians,
so this is consistent), so confirmers run the same workloads per ledger
state:

```
pr_diff_sha256 = sha256 of the exact patch bytes (hardware/pr/<id>/patch.diff)
hw_tree_oid    = git rev-parse <ledger_commit>:hardware     # ledger state pinned
challenge      = lowercase sha256 hex of, newline-joined:
                 "NTS-HW-CHALLENGE-v1", pr_diff_sha256, hw_tree_oid, class
```

Each bundle records `ledger_commit` and `hw_tree_oid`; the verifier
recomputes the challenge offline via `git rev-parse`/`cat-file` at that
commit. Parameters derive deterministically (openssl only):

```
val(i) := first 8 hex chars of sha256("<challenge>:<i>"), i = 0,1,2,3
prefill_tokens = (3072 + val(0) mod 2048) rounded down to a multiple of 256
decode_tokens  = 128 + val(1) mod 128
ctx_tokens     = 32768 + (val(2) mod 5) * 16384
vocab_offset   = val(3) mod (line count of hardware/wordlist.txt)
prompt_words   = ceil(prefill_tokens * 6 / 5); prompt = wordlist lines
                 [vocab_offset, vocab_offset+prompt_words), newline-joined
runs           = 7 (fixed; statistics are never seeded)
```

The seed enters the benchmark in exactly five places: prefill length, decode
length, context length, prompt content (offset and length) — nothing else.
`params.prompt_sha256` pins the derived prompt so a verifier rebuilds it
offline from the wordlist. The challenge changes with every merged
confirmation (the ledger tree grows), so a faked distribution cannot be
amortized — it must be regenerated per (PR, commit, class) and still satisfy
§5's ceilings and peer reproduction.

## 5. Evidence bundle (AMD/HIP)

Collection on the AMD/HIP box (all local, no network):

| command | fields | why costly to fake in consensus |
|---|---|---|
| `rocminfo` | marketing name, gfx target, CU count, SIMDs/CU | from the amdgpu-backed ROCm runtime; must satisfy the CU roofline on decode/prefill tok/s |
| `cat /sys/class/drm/card*/device/mem_info_vram_total` | `vram_bytes` | kernel sysfs; must cover the derived `ctx_tokens` resident set and the engine's allocated-VRAM log lines |
| `lspci -vv -s <busid>` — **replaced**: `LnkCap`/`LnkSta` sit past the 64 bytes a non-root user may read, so the probe reads the amdgpu sysfs instead (`/sys/class/drm/card*/device/current_link_speed` + `current_link_width`, plus `max_*`), normalized to the same shape (`16GT/s x16`) | `pcie.cap`, `pcie.sta` | bounds the DMA demand implied by measured prefill tok/s (Gen3 x16 cannot feed Gen4-class prefill) |
| `uname -r`; `cat /sys/module/amdgpu/version`; `cat /opt/rocm/.info/version` | kernel, amdgpu, ROCm | pins the driver generation; peers reproduce bands on the same versions |
| `cat /etc/os-release`; `lscpu`; `cat /proc/meminfo` | `os`, cpu model + flags, `ram_bytes` | feeds `machine_fp`; AVX2/AVX-512 flags bound the CPU-pool path |
| engine bench, 7 runs | raw per-run prompt/decode tok/s, TTFT ms | the consistency target itself: medians recomputable, spread plausible, within band |

Bundle schema (`hardware/pr/<id>/bundle.json` + detached `bundle.sig`;
`role` is `submission` or `confirmation`):

```json
{ "v": 1, "role": "submission", "class": "amd-gfx1030-cu36-16g",
  "key_fp": "...", "machine_fp": "...", "github": null,
  "ledger_commit": "<40 hex>", "hw_tree_oid": "<40 hex>",
  "pr_diff_sha256": "...", "challenge": "<64 hex>", "wordlist_sha256": "...",
  "params": { "prefill_tokens": 0, "decode_tokens": 0, "ctx_tokens": 0,
              "vocab_offset": 0, "prompt_sha256": "...", "runs": 7,
              "cmd": "<exact engine launch command>" },
  "hw": { "gpu": { "name": "", "gfx": "", "cu": 0, "vram_bytes": 0,
                   "pcie": { "cap": "", "sta": "" } },
          "cpu": "", "cpu_flags": "", "ram_bytes": 0,
          "kernel": "", "amdgpu": "", "rocm": "", "os": "" },
  "bench": { "raw": [ { "run": 1, "prompt_tps": 0.0, "decode_tps": 0.0, "ttft_ms": 0 } ],
             "median": { "prompt_tps": 0.0, "decode_tps": 0.0, "ttft_ms": 0 } } }
```

`hwverify.sh` checks (exit 15/16 on violation): recompute `machine_fp` from
`hw`; verify `params` against the re-derived challenge; ceilings —
decode/prefill ≤ class roofline, implied DMA ≤ `pcie.sta` bandwidth,
resident set ≤ `vram_bytes`, TTFT ≥ prefill-time lower bound; medians
recompute from `raw`; samples pairwise non-identical. Bands live in
`hardware/classes/<class>.json` (roofline constants, medians; tolerances:
decode ±25 %, prefill ±35 %, TTFT ≤ 2×). A new class starts with
`bands_source: submission`; ≥2 mutually-agreeing confirmations outside the
submission's band re-anchor the class and mark it `conflicted`.

## 6. Ledger layout under `hardware/`

```
hardware/
  wordlist.txt                  # prompt vocabulary; sha256 pinned at tool-merge
  classes/<class>.json          # roofline + bands, grown only by counted confirmations
  machines/<key_fp>/
    pub.pem                     # ed25519 public key
    identity.json               # first-seen machine facts, signed by that key
    flags                       # dated plain-text flags, appended by reviewers
  pr/<pr-id>/
    patch.diff                  # exact PR patch bytes (input to pr_diff_sha256)
    submission.json + .sig      # author's bundle
    confirm-<key_fp>.json + .sig
  INDEX                         # generated by `hwverify.sh ladder`; never hand-edited
```

Files are committed by ordinary PRs; git history is the append-only audit
trail. Nothing in `hardware/` is a build input to the engine.

Pinned conventions (part of the P-v1 spec): `hardware/wordlist.txt` is
8,192 lowercase 3–12-char words (filter of `/usr/share/dict/cracklib-small`),
its sha256 pinned at tool-merge (`a23979a1ae03…`); prompt extraction
wraps past end-of-list (the only behavior defined for every offset);
`prompt_sha256` covers the extracted lines **including** trailing
newlines; `hashlines`/`machine_fp`/`challenge` are newline-**joined**
with **no** trailing newline — probe and verifier agree on both.

## 7. Tool specs

Shared exit codes: `0` ok · `10` usage · `11` missing file/git object · `12`
signature invalid · `13` challenge mismatch (replay/copy) · `14` derived
parameters mismatch · `15` hw-block/machine_fp inconsistency · `16` timing
outside class band · `17` ladder-state error · `20` verified **with flags**.

**`tools/hw/hwprobe.sh`** — inputs: `--role submission|confirmation
--class C --pr-id ID --patch PATH --key machine.key [--out DIR] [--dry-run]`.
Checks GPU/ROCm presence; collects §5 fields; computes `pr_diff_sha256`,
`hw_tree_oid`, challenge; derives §4 parameters (`--dry-run`: print them,
exit 0, no benching); runs the engine bench 7× at the derived parameters,
recording the exact launch command; writes `bundle.json`; signs it. Output:
bundle + `.sig` paths on stdout. Network I/O: none — local filesystem and
commands only; repo sync is the contributor's git action, outside the tool.

**`tools/hw/hwverify.sh`** — inputs: `--mode verify|ladder|flags --pr-id ID
[--repo DIR] [--json]`. `verify`: recompute challenge from `ledger_commit`
(offline git) and compare (13); re-derive parameters and compare (14);
verify signature against `machines/<key_fp>/pub.pem` (12; a first-seen key
is accepted only for a class's submission, raising `first-seen-key`,
exit 20); recompute `machine_fp`, run §5 checks (15/16); print verdict +
flags. `ladder`: recompute every `pr/<id>` per §8, regenerate `INDEX`;
`flags`: cross-key/machine analysis (§9).

## 8. Status ladder

Computed, never stored by hand (`INDEX` is generated output):

| status | rule |
|---|---|
| `untested/community` | submission verified (exit 0 or 20), zero counting confirmations |
| `corroborated` | ≥1 counting confirmation, fewer than N |
| `validated` | ≥ N counting confirmations; **N = 3** in P-v1 (changing N is a version bump) |
| `conflicted` | any valid-signature confirmation outside band; resolved only by the §5 re-anchor rule |
| `stale` | `patch.diff` no longer applies to the current tree (historic; bundles kept) |

A confirmation **counts** iff: `verify` exits 0; its `key_fp` differs from
the author's and from every other counting confirmation's; its `machine_fp`
differs from every other counting bundle's; its `class` matches; its
`ledger_commit` is a strict descendant of the submission's (sideways or
older pins do not count). No state requires the author's key online; key
compromise is a signed revocation note in `machines/<key_fp>/flags`.

## 9. Flags (surfaced, never silent)

| flag | trigger |
|---|---|
| `self-confirm` | confirmation's `key_fp` or `machine_fp` equals the submission's |
| `key-shared` | one `key_fp` under two `machine_fp`s |
| `rebind` | one `machine_fp` under a new `key_fp` |
| `key-cluster:<handle>` | many key_fps claim the same `github` |
| `identical-raw` | pairwise-identical raw samples (copied numbers) |
| `band-violation` | valid signature, timings outside class band |
| `stale-ledger` | bundle's `ledger_commit` not a descendant of the submission's |
| `first-seen-key` | key not previously recorded in `machines/` |

Flags never auto-reject; `hwverify.sh flags` prints them, `INDEX` carries
them, and the PR text must address them (§10). Tripping `key-cluster` by
owning several machines is expected and acceptable; those keys counting as
independent confirmations of each other's work is not — the §8 distinctness
rule blocks it within one PR, cross-PR clusters are reviewer judgment.

## 10. Contributor PR flow

1. Build and run per [README.md](../README.md) until documented metrics
   align ([AGENTS.md](../AGENTS.md): a passing run is the entry ticket).
2. Generate the machine key; `machine.key` never touches the publishing path.
3. Write the engine patch as a minimal diff to existing files; export its
   bytes unmodified as `patch.diff`; `hwprobe.sh --role submission
   --dry-run` shows the challenge and parameters, then run it for real.
4. Stage under `hardware/`: `patch.diff`, `submission.json` + `.sig`,
   `machines/<key_fp>/{pub.pem,identity.json}`, and `classes/<class>.json`
   if the class is new.
5. Open one PR with the engine patch **and** the ledger additions; the body
   states `class`, `key_fp`, `machine_fp`, challenge, and addresses flags.
6. Confirmation machines fetch the PR branch (their own git action), run
   `hwprobe.sh --role confirmation`, and open a follow-up PR adding
   `confirm-<key_fp>.json` + `.sig` only. The agent team lands confirmations
   after `hwverify.sh verify` passes and regenerates `INDEX`.

## 11. What the maintenance-model agent team checks on a hardware PR

1. Diff shape per [AGENTS.md](../AGENTS.md): engine changes stay minimal
   patches to existing files; the only new files are the declared
   `tools/hw/` scripts and `hardware/` ledger entries, audited under the
   same rule — no endpoints, no downloads. Carve-out: `tools/hw/`'s own
   loopback client (bash `/dev/tcp` to `127.0.0.1`, the literal string
   `HTTP/1.1`) is permitted — it drives the locally launched engine being
   benched, nothing leaves the machine; any other `curl`/`wget`/`nc`/
   `ssh`/outbound `http` in the diff is a decline. Tool dependencies:
   bash, openssl, jq — jq's presence is checked in the audit list.
2. `patch.diff` is byte-identical to the PR's git diff (`pr_diff_sha256`
   recomputes); `hwverify.sh verify` exits 0 on the submission and every
   counting confirmation; `ladder` output matches the `INDEX` being landed.
3. `classes/<class>.json` band edits trace to counted confirmations only;
   `INDEX` was regenerated, not hand-edited; every flag in the report is
   addressed in the PR text.
4. Claimed hw facts are checked against
   [SUPPORTED-HARDWARE.md](../SUPPORTED-HARDWARE.md)'s known-not-working
   list: a <12 GB VRAM class does not enter `validated` by confirmation
   volume alone — the operator's refusals stand above the ladder.
5. Measured-claims voice: bundles carry ranges and raw n=7 samples; no
   single-number claim enters docs from an `untested/community` state.

## 13. Partial attestation (per-model scope; P-v1.1)

A submission may name ONE model: `hwprobe.sh --model q40` (Qwen4-35B-A3B) or `--model q38`
(Qwen3.8-Flash-Next); the default is q38 for pre-v2-bundle compatibility. The bundle's `model`
field is authoritative and the verifier surfaces it on every verdict - a v1 bundle without the
field reads `unspecified`, and its ledger entry must state the scope by hand. Confirmations
promote a scope only when they carry the SAME model: three machines confirming q40 make the
entry `validated (q40)`, never silently `validated`. Every earned row of
SUPPORTED-HARDWARE.md then reads with its scope - "attested: q40 (q38/ink not submitted)" -
surfaced, never silent. A user who only runs or only wants to submit Qwen4 loses nothing by
saying so; the entry simply records it.

## 12. What this cannot prove

It cannot prove the measurements came from the claimed physical machine: a
sufficiently resourced adversary can simulate the stack. It proves the
numbers are bound to one patch, one ledger state, and one declared class
under a key that peers with distinct keys independently reproduced at
seeded, non-pre-bakeable parameters. N distinct machines, keys, and
operators agreeing within band is the strongest claim this system makes.
