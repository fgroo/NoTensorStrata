#!/usr/bin/env bash
# tools/hw/hwverify.sh — verify signed hardware-evidence bundles and compute the status ladder
# (docs/HW-ATTESTATION-PROTOCOL.md, P-v1). Fully offline: files, git objects, openssl. Bash, jq, openssl;
# no python; no network. Writes exactly one file: hardware/INDEX, and only in ladder mode.
#
# usage: hwverify.sh --mode verify|ladder|flags --pr-id ID [--repo DIR] [--json]
#   verify  verify every bundle under hardware/pr/<id>/ (submission.json, then each confirm-*.json):
#           signature against machines/<key_fp>/pub.pem, challenge re-computation from the bundle's
#           ledger_commit, parameter re-derivation, machine_fp re-computation, the §5 ceilings and the
#           class band. One verdict line per bundle; exits with the worst bundle's code.
#   ladder  re-compute the §8 status of every hardware/pr/<id> (untested/community · corroborated ·
#           validated · conflicted · stale) from the bundles alone and regenerate hardware/INDEX.
#           --pr-id is accepted for symmetry with the other modes; the INDEX always covers every PR.
#   flags   the §10 cross-key/machine analysis, ledger-wide: self-confirm (per --pr-id), key-shared,
#           rebind, key-cluster:<handle>, plus reviewer-recorded flags under machines/<key_fp>/flags.
#
# Shared exit codes: 0 ok · 10 usage · 11 missing file/git object · 12 signature invalid (or bundle
# malformed / key not recorded) · 13 challenge mismatch (replay/copy) · 14 derived parameters mismatch ·
# 15 hw-block/machine_fp inconsistency · 16 timing outside class band or inconsistent statistics ·
# 17 ladder-state error (no submission, unanchored bands) · 20 verified WITH flags (report lists them).
#
# A first-seen key (no machines/<key_fp>/flags yet) verifies at exit 20 with the first-seen-key flag —
# flags never auto-reject (§10) — but §8 counts only exit-0 confirmations, so an unrecorded key's
# confirmation does not move the ladder until a reviewer lands the key. Checks run in protocol order per
# bundle; the first failing code wins. A band-violating confirmation (exit 16, valid signature) is
# exactly §8's conflicted input: the ladder reads it, the PR text must address it.
set -euo pipefail

RUNS=7
N_VALIDATE=3          # §8: N = 3 in P-v1 (changing N is a protocol version bump)

usage() { grep -E '^# (usage|   verify|   ladder|   flags|Shared exit)' "$0" | sed 's/^# \{0,1\}//'; exit 10; }
die() { local code=$1; shift; echo "hwverify: $*" >&2; exit "$code"; }
need() { command -v "$1" >/dev/null || die 10 "missing dependency: $1"; }

MODE= PRID= REPO= JSON=0
while (($#)); do
  case $1 in
    --mode) MODE=${2:?}; shift 2;;
    --pr-id) PRID=${2:?}; shift 2;;
    --repo) REPO=${2:?}; shift 2;;
    --json) JSON=1; shift;;
    -h|--help) usage;;
    *) usage;;
  esac
done
case $MODE in verify|flags) [ -n "$PRID" ] || die 10 "--mode $MODE needs --pr-id";;
              ladder) :;;
              *) die 10 "--mode must be verify, ladder or flags";; esac
[ -z "$PRID" ] || [[ "$PRID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die 10 "bad --pr-id: $PRID"
need git; need openssl; need jq
REPO=${REPO:-"$(dirname "$(readlink -f "$0")")/../.."}
REPO=$(readlink -f "$REPO")
HW=$REPO/hardware
[ -d "$HW" ] || die 11 "no hardware/ ledger under $REPO"
cd "$REPO"
git rev-parse --is-inside-work-tree >/dev/null || die 11 "$REPO is not a git work tree"

hashlines() { printf '%s\n%s\n%s\n%s' "$1" "$2" "$3" "$4" | sha256sum | cut -d' ' -f1; }
# machine_fp (§3), from a bundle's hw block: newline-joined lowercased machine facts
machine_fp_of() {  # args: name gfx cu vram cpu ram
  printf '%s\n%s\n%s\n%s\n%s\n%s' "$1" "$2" "$3" "$4" "$5" "$6" \
    | tr '[:upper:]' '[:lower:]' | sha256sum | cut -c1-32
}
# the prompt rebuilt from the committed wordlist at [off, off+words) with wraparound (§4; the exact
# bytes hwprobe hashed into params.prompt_sha256)
rebuild_prompt() {  # args: off words
  local total off=$1 words=$2 head_n
  total=$(grep -c '' "$HW/wordlist.txt")
  if (( off + words <= total )); then
    sed -n "$((off + 1)),$((off + words))p" "$HW/wordlist.txt"
  else
    head_n=$(( words - (total - off) ))
    { sed -n "$((off + 1)),${total}p" "$HW/wordlist.txt"; sed -n "1,${head_n}p" "$HW/wordlist.txt"; }
  fi | sha256sum | cut -d' ' -f1
}

# ---- verify one bundle: prints verdict on stdout, returns the shared exit code --------------------
# Runs with -e suspended (every caller does `out=$(verify_bundle …) || rc=$?`), so early returns are safe.
verify_bundle() {  # args: bundle.json bundle.sig pr-id
  local bfile=$1 sfile=$2 prid=$3 flags=()
  local f role class key_fp machine_fp ledger tree pdsha challenge wlsha pub
  jf() { jq -r "$1" "$bfile" 2>/dev/null || echo ""; }

  # structure + signature (12): the signature covers the exact bytes of bundle.json (§3)
  jq -e . "$bfile" >/dev/null 2>&1 || { echo "malformed JSON"; return 12; }
  role=$(jf .role); class=$(jf .class); model=$(jf .model); key_fp=$(jf .key_fp); machine_fp=$(jf .machine_fp)
  ledger=$(jf .ledger_commit); tree=$(jf .hw_tree_oid); pdsha=$(jf .pr_diff_sha256)
  challenge=$(jf .challenge); wlsha=$(jf .wordlist_sha256)
  for f in "$role" "$class" "$key_fp" "$machine_fp" "$ledger" "$tree" "$pdsha" "$challenge" "$wlsha"; do
    [ -n "$f" ] && [ "$f" != null ] || { echo "bundle is missing required fields"; return 12; }
  done
  [[  "$key_fp"    =~ ^[0-9a-f]{32}$ ]] && [[ "$machine_fp" =~ ^[0-9a-f]{32}$ ]] \
    && [[ "$ledger" =~ ^[0-9a-f]{40}$ ]] && [[ "$tree"     =~ ^[0-9a-f]{40}$ ]] \
    && [[ "$challenge" =~ ^[0-9a-f]{64}$ ]] && [[ "$pdsha" =~ ^[0-9a-f]{64}$ ]] \
    && [[ "$wlsha" =~ ^[0-9a-f]{64}$ ]] \
    || { echo "bundle fingerprints are malformed"; return 12; }
  case $role in submission|confirmation) ;; *) echo "bad role"; return 12;; esac
  # v2 bundles carry the attested model scope (P-v1.1 §13); v1 bundles predate it - surfaced, not silent
  echo "model: ${model:-unspecified (v1 bundle: the ledger entry must state the scope by hand)}"
  pub=$HW/machines/$key_fp/pub.pem
  [ -f "$pub" ] || { echo "machines/${key_fp:0:12}…/pub.pem not recorded"; return 12; }
  [ -f "$sfile" ] || { echo "no signature file"; return 12; }
  openssl pkeyutl -verify -pubin -inkey "$pub" -rawin -in "$bfile" -sigfile "$sfile" \
    >/dev/null 2>&1 || { echo "signature does not verify against machines/${key_fp:0:12}…/pub.pem"; return 12; }

  # challenge (13): recomputed offline from the bundle's own ledger_commit + the PR's patch bytes
  git cat-file -e "$ledger^{commit}" 2>/dev/null \
    || { echo "ledger_commit ${ledger:0:12}… not in this repo"; return 11; }
  local tree2 pdsha2 challenge2 patch=$HW/pr/$prid/patch.diff
  tree2=$(git rev-parse "$ledger:hardware" 2>/dev/null) \
    || { echo "ledger_commit ${ledger:0:12}… has no hardware/ tree"; return 11; }
  [ -f "$patch" ] || { echo "patch.diff missing from the ledger"; return 11; }
  pdsha2=$(sha256sum "$patch" | cut -d' ' -f1)
  [ "$pdsha2" = "$pdsha" ] || { echo "patch bytes differ from pr_diff_sha256 (replay/copy)"; return 13; }
  [ "$tree2" = "$tree" ] || { echo "hardware tree at ledger_commit differs from hw_tree_oid"; return 13; }
  challenge2=$(hashlines NTS-HW-CHALLENGE-v1 "$pdsha" "$tree" "$class")
  [ "$challenge2" = "$challenge" ] || { echo "challenge mismatch (replay/copy)"; return 13; }

  # parameters (14): re-derived from the challenge; the wordlist must be the pinned one
  local wlsha2 total prefill decode ctx off words psha2
  wlsha2=$(sha256sum "$HW/wordlist.txt" | cut -d' ' -f1)
  [ "$wlsha2" = "$wlsha" ] || { echo "hardware/wordlist.txt is not the pinned one"; return 14; }
  total=$(grep -c '' "$HW/wordlist.txt")
  val() { printf '%s:%d' "$challenge" "$1" | sha256sum | cut -c1-8; }
  prefill=$(( (3072 + 16#$(val 0) % 2048) / 256 * 256 ))
  decode=$(( 128 + 16#$(val 1) % 128 ))
  ctx=$(( 32768 + (16#$(val 2) % 5) * 16384 ))
  off=$(( 16#$(val 3) % total ))
  words=$(( (prefill * 6 + 4) / 5 ))
  psha2=$(rebuild_prompt "$off" "$words")
  local bp bde bct bof bpsha brun bcmd
  bp=$(jq -r '.params.prefill_tokens' "$bfile"); bde=$(jq -r '.params.decode_tokens' "$bfile")
  bct=$(jq -r '.params.ctx_tokens' "$bfile");    bof=$(jq -r '.params.vocab_offset' "$bfile")
  bpsha=$(jq -r '.params.prompt_sha256' "$bfile"); brun=$(jq -r '.params.runs' "$bfile")
  bcmd=$(jq -r '.params.cmd // ""' "$bfile")
  [ "$bp" = "$prefill" ] && [ "$bde" = "$decode" ] && [ "$bct" = "$ctx" ] && [ "$bof" = "$off" ] \
    && [ "$bpsha" = "$psha2" ] && [ "$brun" = "$RUNS" ] && [ -n "$bcmd" ] \
    || { echo "derived parameters differ from the bundle"; return 14; }

  # hardware block + machine_fp (15)
  local gname gfx cu vram pcap psta cpu flags_hw ram kernel amdgpu rocm os mf2
  gname=$(jf .hw.gpu.name); gfx=$(jf .hw.gpu.gfx); cu=$(jq -r '.hw.gpu.cu' "$bfile")
  vram=$(jq -r '.hw.gpu.vram_bytes' "$bfile")
  pcap=$(jf .hw.gpu.pcie.cap); psta=$(jf .hw.gpu.pcie.sta)
  cpu=$(jf .hw.cpu); flags_hw=$(jf .hw.cpu_flags); ram=$(jq -r '.hw.ram_bytes' "$bfile")
  kernel=$(jf .hw.kernel); amdgpu=$(jf .hw.amdgpu); rocm=$(jf .hw.rocm); os=$(jf .hw.os)
  for f in "$gname" "$gfx" "$cpu" "$pcap" "$psta" "$kernel" "$amdgpu" "$rocm" "$os"; do
    [ -n "$f" ] && [ "$f" != null ] || { echo "hw block incomplete"; return 15; }
  done
  awk -v a="$cu" -v b="$vram" -v c="$ram" 'BEGIN{exit !(a > 0 && b > 0 && c > 0)}' \
    || { echo "hw block has non-positive cu/vram/ram"; return 15; }
  mf2=$(machine_fp_of "$gname" "$gfx" "$cu" "$vram" "$cpu" "$ram")
  [ "$mf2" = "$machine_fp" ] || { echo "machine_fp does not recompute from hw"; return 15; }
  local ident=$HW/machines/$key_fp/identity.json
  if [ -f "$ident" ]; then
    openssl pkeyutl -verify -pubin -inkey "$pub" -rawin -in "$ident" -sigfile "${ident%.json}.sig" \
      >/dev/null 2>&1 || { echo "identity.json does not verify under the same key"; return 15; }
    [ "$(jq -r .machine_fp "$ident")" = "$machine_fp" ] \
      || { echo "identity.json binds this key to another machine_fp"; return 15; }
  fi

  # class match (15), then the §5 ceilings (15/16)
  local cls=$HW/classes/$class.json
  [ -f "$cls" ] || { echo "class file missing: $cls"; return 11; }
  jq -e --arg gfx "$gfx" --argjson cu "$cu" --argjson vram "$vram" \
        '.gfx == $gfx and .cu == $cu and (.vram_bytes_min | not or $vram >= .)' "$cls" >/dev/null \
    || { echo "bundle hw does not match class $class"; return 15; }
  local dmax pmax kvb dmab
  dmax=$(jq -r '.roofline.decode_tps_max' "$cls"); pmax=$(jq -r '.roofline.prefill_tps_max' "$cls")
  kvb=$(jq -r '.roofline.kv_bytes_per_token' "$cls")
  dmab=$(jq -r '.roofline.dma_bytes_per_prefill_token // 0' "$cls")
  awk -v a="$dmax" -v b="$pmax" -v c="$kvb" 'BEGIN{exit !(a > 0 && b > 0 && c > 0)}' \
    || { echo "class file has unusable roofline constants"; return 11; }

  # statistics (16): medians recompute, 7 raw samples, pairwise distinct
  local nraw mp md mt bmp bmd bmt dup
  nraw=$(jq '.bench.raw | length' "$bfile")
  [ "$nraw" = "$RUNS" ] || { echo "bench.raw has $nraw samples, not $RUNS"; return 16; }
  mp=$(jq '[.bench.raw[].prompt_tps] | sort | .[3]' "$bfile")
  md=$(jq '[.bench.raw[].decode_tps] | sort | .[3]' "$bfile")
  mt=$(jq '[.bench.raw[].ttft_ms]    | sort | .[3]' "$bfile")
  bmp=$(jq -r '.bench.median.prompt_tps' "$bfile"); bmd=$(jq -r '.bench.median.decode_tps' "$bfile")
  bmt=$(jq -r '.bench.median.ttft_ms' "$bfile")
  awk -v a="$mp" -v b="$bmp" 'BEGIN{exit !(a == b)}' \
    && awk -v a="$md" -v b="$bmd" 'BEGIN{exit !(a == b)}' \
    && awk -v a="$mt" -v b="$bmt" 'BEGIN{exit !(a == b)}' \
    || { echo "bundle medians do not recompute from raw"; return 16; }
  dup=$(jq '(.bench.raw | map([.prompt_tps, .decode_tps, .ttft_ms]) | unique | length) < (.bench.raw | length)' "$bfile")
  [ "$dup" = true ] && flags+=("identical-raw")

  # ceilings: roofline throughput, implied DMA vs the link's current state, TTFT lower bound,
  # resident set vs the card's VRAM (§5)
  awk -v m="$md" -v r="$dmax" 'BEGIN{exit !(m <= r)}' \
    || { echo "decode $md tok/s exceeds the class roofline $dmax"; return 16; }
  awk -v m="$mp" -v r="$pmax" 'BEGIN{exit !(m <= r)}' \
    || { echo "prefill $mp tok/s exceeds the class roofline $pmax"; return 16; }
  local sta_bps sta_gbps sta_w
  read -r sta_gbps sta_w <<<"$(sed -nE 's/^([0-9]+)GT\/s (x[0-9]+)$/\1 \2/p' <<<"$psta")"
  [ -n "${sta_gbps:-}" ] || { echo "pcie.sta unparseable: $psta"; return 15; }
  sta_bps=$(awk -v g="$sta_gbps" -v w="${sta_w#x}" 'BEGIN{printf "%.0f", g * (128/130) * w / 8 * 1000000000}')
  awk -v imp="$(awk -v m="$mp" -v d="$dmab" 'BEGIN{printf "%.0f", m * d}')" -v cap="$sta_bps" \
    'BEGIN{exit !(imp <= cap)}' \
    || { echo "implied DMA demand exceeds the $psta link"; return 16; }
  awk -v t="$mt" -v p="$prefill" -v r="$pmax" 'BEGIN{exit !(t >= p / r * 1000)}' \
    || { echo "ttft ${mt}ms is below the prefill-time lower bound at $prefill tokens"; return 16; }
  awk -v kv="$kvb" -v c="$ctx" -v v="$vram" 'BEGIN{exit !(kv * c <= v)}' \
    || { echo "resident set at ctx_tokens=$ctx exceeds the claimed VRAM"; return 15; }

  # class band (16 + band-violation): a submission with bands.source=submission (or empty bands) anchors
  # the class; every other bundle compares against the submission's medians (± v1 tolerances)
  local band_src bd bpref bt btol_d btol_p btol_t sub
  sub=$HW/pr/$prid/submission.json
  band_src=$(jq -r '.bands.source // "submission"' "$cls")
  btol_d=$(jq -r '.tol.decode // 0.25' "$cls"); btol_p=$(jq -r '.tol.prefill // 0.35' "$cls")
  btol_t=$(jq -r '.tol.ttft // 2.0' "$cls")
  if [ "$role" = submission ] && [ "$band_src" = submission ]; then
    :
  else
    [ -f "$sub" ] || { echo "no submission to band against"; return 17; }
    if [ "$role" = submission ]; then   # an anchored class: the submission compares against the table
      bd=$(jq -r '.bands.decode_tps // empty' "$cls")
      bpref=$(jq -r '.bands.prefill_tps // empty' "$cls")
      bt=$(jq -r '.bands.ttft_ms // empty' "$cls")
      [ -n "$bd" ] && [ -n "$bpref" ] && [ -n "$bt" ] \
        || { echo "class bands are not anchored"; return 17; }
    else                                # a confirmation: against the submission's own medians
      bd=$(jq -r '.bench.median.decode_tps' "$sub")
      bpref=$(jq -r '.bench.median.prompt_tps' "$sub")
      bt=$(jq -r '.bench.median.ttft_ms' "$sub")
    fi
    awk -v m="$md" -v b="$bd" -v t="$btol_d" 'BEGIN{exit !(m >= b*(1-t) && m <= b*(1+t))}' \
      && awk -v m="$mp" -v b="$bpref" -v t="$btol_p" 'BEGIN{exit !(m >= b*(1-t) && m <= b*(1+t))}' \
      && awk -v m="$mt" -v b="$bt" -v t="$btol_t" 'BEGIN{exit !(m <= b*t)}' \
      || { echo "timings outside the class band [band-violation]"; return 16; }
  fi

  # soft flags (§10) — surfaced, never silent
  [ -f "$HW/machines/$key_fp/flags" ] || flags+=("first-seen-key")
  if [ "$role" != submission ] && [ -f "$sub" ]; then
    [ "$(jq -r .key_fp "$sub")" != "$key_fp" ] && [ "$(jq -r .machine_fp "$sub")" != "$machine_fp" ] \
      || flags+=("self-confirm")
  fi
  local rc=0 v=verified
  ((${#flags[@]})) && { rc=20; v="verified with flags"; }
  local flist="-"
  ((${#flags[@]})) && flist=$(IFS=,; echo "${flags[*]}")
  if (( JSON )); then
    local fj='[]'
    ((${#flags[@]})) && fj=$(printf '%s\n' "${flags[@]}" | jq -R . | jq -s .)
    jq -n --arg file "$(basename "$bfile")" --arg role "$role" --argjson rc "$rc" --argjson flags "$fj" \
      '{file: $file, role: $role, rc: $rc, flags: $flags}'
  else
    echo "$(basename "$bfile"): exit $rc — $v [$flist]"
  fi
  return "$rc"
}

# ---- verify mode: every bundle of one PR; overall exit = first hard failure (11-17), else ------
# 20 when any bundle verified only with flags, else 0.
mode_verify() {
  local prdir=$HW/pr/$PRID worst=0 hard=0 rc out
  [ -d "$prdir" ] || die 11 "no such PR in the ledger: hardware/pr/$PRID"
  local -a files=()
  [ -f "$prdir/submission.json" ] && files+=("$prdir/submission.json")
  while IFS= read -r f; do files+=("$f"); done < <(find "$prdir" -maxdepth 1 -name 'confirm-*.json' | sort)
  ((${#files[@]})) || die 11 "no bundles under hardware/pr/$PRID"
  for f in "${files[@]}"; do
    rc=0
    out=$(verify_bundle "$f" "${f%.json}.sig" "$PRID") || rc=$?
    echo "$out"
    (( rc >= 11 && rc <= 17 )) && [ "$hard" = 0 ] && hard=$rc
    (( rc == 20 )) && worst=20
  done
  if [ "$hard" != 0 ]; then worst=$hard; fi
  echo "hwverify: hardware/pr/$PRID overall exit $worst" >&2
  return "$worst"
}

# ---- ladder mode: §8 statuses from the bundles alone; regenerate hardware/INDEX -------------------
mode_ladder() {
  local idx_tmp
  idx_tmp=$(mktemp)
  trap 'rm -f "$idx_tmp"' EXIT
  {
    echo "# hardware/INDEX — generated by tools/hw/hwverify.sh ladder; derived, never hand-edited."
    echo "# pr-id | status | class | key_fp | machine_fp | counting confirmations"
  } > "$idx_tmp"
  # verify_bundle runs inside the pipeline subshell below, so its verdict lines are captured, not mixed
  # into INDEX; the per-PR line is the ladder's derived output.
  find "$HW/pr" -mindepth 1 -maxdepth 1 -type d | sort | while read -r prdir; do
    local prid rc st vout class akey amfp sublc subok=0 conflicted=0 counting=0
    local cfile ckey cmfp clc crc confkeys confmfps
    prid=$(basename "$prdir")
    local sub=$prdir/submission.json
    if [ ! -f "$sub" ]; then
      echo "hwverify: hardware/pr/$prid has no submission.json (ladder-state error)" >&2
      printf '%s %s\n' "$prid" "error"
      continue
    fi
    # the submission anchors the PR: class, author key/machine, and the band confirmers compare against
    class=$(jq -r .class "$sub"); akey=$(jq -r .key_fp "$sub"); amfp=$(jq -r .machine_fp "$sub")
    sublc=$(jq -r .ledger_commit "$sub")
    rc=0; vout=$(verify_bundle "$sub" "${sub%.json}.sig" "$prid") || rc=$?
    [ "$rc" = 16 ] && conflicted=1
    if [ "$rc" = 0 ] || [ "$rc" = 20 ]; then subok=1; fi
    confkeys=(); confmfps=()
    for cfile in $(find "$prdir" -maxdepth 1 -name 'confirm-*.json' | sort); do
      crc=0; vout=$(verify_bundle "$cfile" "${cfile%.json}.sig" "$prid") || crc=$?
      [ "$crc" = 16 ] && conflicted=1
      [ "$crc" = 0 ] || continue          # §8: a confirmation counts iff verify exits 0
      ckey=$(jq -r .key_fp "$cfile"); cmfp=$(jq -r .machine_fp "$cfile")
      clc=$(jq -r .ledger_commit "$cfile")
      # class match + distinct key and machine among counting bundles (§8)
      [ "$(jq -r .class "$cfile")" = "$class" ] || continue
      [ "$ckey" != "$akey" ] || continue
      case " ${confkeys[*]} " in *" $ckey "*) continue;; esac
      case " ${confmfps[*]} " in *" $cmfp "*) continue;; esac
      # ledger moved forward: the confirmation's commit is a strict descendant of the submission's
      if git cat-file -e "$clc^{commit}" 2>/dev/null && git cat-file -e "$sublc^{commit}" 2>/dev/null \
         && [ "$clc" != "$sublc" ] && git merge-base --is-ancestor "$sublc" "$clc" 2>/dev/null; then
        confkeys+=("$ckey"); confmfps+=("$cmfp"); counting=$((counting + 1))
      fi
    done
    # status (§8): stale first (historic), then conflicted, then the counting ladder
    if ! git apply --check "$prdir/patch.diff" 2>/dev/null; then
      st=stale
    elif (( conflicted )); then
      st=conflicted
    elif [ "$subok" = 0 ]; then
      st=invalid   # the submission itself fails verify — the ladder cannot vouch for it
    elif (( counting >= N_VALIDATE )); then
      st=validated
    elif (( counting >= 1 )); then
      st=corroborated
    else
      st=untested/community
    fi
    printf '%s %s %s %s %s %s\n' "$prid" "$st" "$class" "$akey" "$amfp" "$counting"
  done >> "$idx_tmp"
  mv "$idx_tmp" "$HW/INDEX"
  trap - EXIT
  echo "hwverify: regenerated $HW/INDEX" >&2
  cat "$HW/INDEX"
  if (( JSON )); then jq -Rn --rawfile i "$HW/INDEX" '$i'; fi
  return 0
}

# ---- flags mode: the §10 cross-key/machine analysis ------------------------------------------------
mode_flags() {
  local any=0 kfp mfp gh
  echo "== cross-key/machine analysis (hardware/ ledger) =="
  # one key under several machine_fps (key-shared), one machine under several keys (rebind)
  local -A k2m=() m2k=()
  while IFS=$'\t' read -r kfp mfp; do
    [ -n "$kfp" ] && [ "$kfp" != null ] && [ -n "$mfp" ] || continue
    k2m[$kfp]+="$mfp "; m2k[$mfp]+="$kfp "
  done < <({ find "$HW/machines" -name identity.json 2>/dev/null | while read -r i; do
               jq -r '[.key_fp, .machine_fp] | @tsv' "$i" 2>/dev/null; done
             find "$HW/pr" -name '*.json' 2>/dev/null | sort | while read -r b; do
               jq -r '[.key_fp, .machine_fp] | @tsv' "$b" 2>/dev/null; done; })
  for kfp in "${!k2m[@]}"; do
    set -- ${k2m[$kfp]}
    (( $# > 1 )) && { echo "FLAG key-shared: key ${kfp:0:12}… under $# machine fingerprints"; any=1; }
  done
  for mfp in "${!m2k[@]}"; do
    set -- ${m2k[$mfp]}
    (( $# > 1 )) && { echo "FLAG rebind: machine ${mfp:0:12}… under $# keys"; any=1; }
  done
  # one github handle under several keys (key-cluster:<handle>)
  local -A g2k=()
  while IFS=$'\t' read -r kfp gh; do
    [ -n "$kfp" ] && [ -n "$gh" ] && [ "$gh" != null ] || continue
    g2k[$gh]+="$kfp "
  done < <(find "$HW/pr" -name '*.json' 2>/dev/null | sort | while read -r b; do
             jq -r '[.key_fp, (.github // "")] | @tsv' "$b" 2>/dev/null; done)
  for gh in "${!g2k[@]}"; do
    set -- ${g2k[$gh]}
    (( $# > 1 )) && { echo "FLAG key-cluster:$gh: $# keys claim this handle"; any=1; }
  done
  # self-confirm within one PR (§10: confirmation repeats the submission's key or machine)
  local prdir sub cfile
  for prdir in "$HW"/pr/*/; do
    [ -f "$prdir/submission.json" ] || continue
    [ -z "$PRID" ] || [ "$(basename "$prdir")" = "$PRID" ] || continue
    sub=$prdir/submission.json
    for cfile in "$prdir"/confirm-*.json; do
      [ -f "$cfile" ] || continue
      if [ "$(jq -r .key_fp "$cfile")" = "$(jq -r .key_fp "$sub")" ] \
         || [ "$(jq -r .machine_fp "$cfile")" = "$(jq -r .machine_fp "$sub")" ]; then
        echo "FLAG self-confirm: $(basename "$cfile") in $(basename "$prdir") repeats the submission's key or machine"
        any=1
      fi
    done
  done
  # reviewer-recorded flags under machines/<key_fp>/flags (dated, appended by reviewers)
  local fl
  for fl in "$HW"/machines/*/flags; do
    [ -f "$fl" ] || continue
    echo "recorded on $(basename "$(dirname "$fl")"):"; sed 's/^/  /' "$fl"
    any=1
  done
  (( any )) || echo "no flags."
  return 0
}

case $MODE in
  verify) mode_verify;;
  ladder) mode_ladder;;
  flags)  mode_flags;;
esac
