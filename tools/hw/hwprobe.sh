#!/usr/bin/env bash
# tools/hw/hwprobe.sh — collect a signed hardware-evidence bundle (docs/HW-ATTESTATION-PROTOCOL.md, P-v1).
#
# One run binds one patch (its exact bytes), one ledger state (HEAD:hardware), and one hardware class to 7
# engine-bench runs at challenge-derived parameters, signs the bundle with this machine's ed25519 key and
# writes bundle + signature for staging under hardware/. Bash, openssl and jq only; no python. No network:
# the script reads the local filesystem and drives the locally launched engine server only — AGENTS.md's one
# legitimate network use is "serving the local operator's client on loopback", and that is all this tool
# does (a raw HTTP/1.1 client over bash's /dev/tcp to 127.0.0.1; no helper, no endpoint leaves the machine).
#
# usage: hwprobe.sh --role submission|confirmation --class C --pr-id ID --patch PATH --key machine.key
#                   [--out DIR] [--github HANDLE] [--dry-run]
#   --role submission    the PR author's bundle (lands as hardware/pr/<id>/submission.json)
#   --role confirmation  an independent machine's re-run (lands as confirm-<key_fp>.json); --patch must be
#                        the PR's hardware/pr/<id>/patch.diff fetched from the PR branch (the challenge
#                        pins its bytes, so a copied or drifted patch fails the verifier, not this probe)
#   --out DIR            staging dir (default hardware/staging/<pr-id>): bundle + .sig land here, plus
#                        bench-config.json (the derived launch config), pub.pem, and identity.json + .sig
#                        on this machine's first run
#   --github HANDLE      optional, self-claimed, signed like everything else (protocol §3)
#   --dry-run            print challenge + derived parameters and exit 0; no bench, no files written
#
# exit: 0 ok · 1 bench failure (engine missing or sick, prompt cache leaked, server did not come up)
#       · 10 usage · 11 missing file or git object · 15 local hardware does not match the class
#       (the protocol's shared table applies to both tools).
#
# Order matters: the challenge pins HEAD:hardware, so the ledger must be committed before probing —
#   git add hardware && git commit
# (protocol §11: patch.diff staged under hardware/pr/<id>/ first, then this tool).
#
# Per run the engine bench runs ONE model's documented posture (--model: q38 = the UD posture, q40 = the
# Qwen4 posture) at the derived
# --max-context: launch, wait for /health, one chat completion with the derived prompt, read the engine's
# own timing line from the config's log file. The server restarts between runs: the engine's prompt cache
# would otherwise re-serve run 1's prefill and runs 2..7 would measure the cache, not the prefill.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."   # repo root

RUNS=7
LOAD_TIMEOUT=900      # s: the pack pin (40 GB into RAM) is the slow part of a start
REQ_TIMEOUT=1800      # s: one prefill + decode

usage() { grep -E '^# (usage|  --|exit)' "$0" | sed 's/^# \{0,1\}//'; exit 10; }
die() { local code=$1; shift; echo "hwprobe: $*" >&2; exit "$code"; }
need() { command -v "$1" >/dev/null || die 10 "missing dependency: $1"; }

ROLE= CLASS= PRID= PATCH= KEY= OUT= GITHUB=null MODEL=q38 DRY=0
while (($#)); do
  case $1 in
    --role) ROLE=${2:?}; shift 2;;
    --model) MODEL=${2:?}; shift 2;;
    --class) CLASS=${2:?}; shift 2;;
    --pr-id) PRID=${2:?}; shift 2;;
    --patch) PATCH=${2:?}; shift 2;;
    --key) KEY=${2:?}; shift 2;;
    --out) OUT=${2:?}; shift 2;;
    --github) GITHUB=${2:?}; shift 2;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage;;
    *) usage;;
  esac
done
case $MODEL in q38|q40) ;; *) die 10 "unknown --model $MODEL (q40 | q38)";; esac
case $ROLE in submission|confirmation) ;; *) die 10 "--role must be submission or confirmation";; esac
[ -n "$CLASS" ] && [ -n "$PRID" ] && [ -n "$KEY" ] && [ -n "$PATCH" ] \
  || die 10 "--class, --pr-id, --patch, --key are required"
[ -f "$PATCH" ] || die 11 "patch not found: $PATCH"
[ -f "$KEY" ] || die 11 "key not found: $KEY"
openssl pkey -in "$KEY" -noout -text 2>/dev/null | grep -q 'ED25519' \
  || die 10 "not an ed25519 private key: $KEY"
OUT=${OUT:-hardware/staging/$PRID}

need git; need openssl; need jq; need rocm-smi; need rocminfo
git rev-parse --is-inside-work-tree >/dev/null || die 11 "not inside the repository"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# ---- the challenge (§4): sha256 over newline-joined fields, no trailing newline -------------------
hashlines() { printf '%s\n%s\n%s\n%s' "$1" "$2" "$3" "$4" | sha256sum | cut -d' ' -f1; }

PR_DIFF_SHA=$(sha256sum -- "$PATCH" | cut -d' ' -f1)
LEDGER_COMMIT=$(git rev-parse HEAD)
HW_TREE_OID=$(git rev-parse "$LEDGER_COMMIT:hardware" 2>/dev/null) \
  || die 11 "HEAD:hardware does not exist - commit the ledger first (git add hardware && git commit)"
CHALLENGE=$(hashlines NTS-HW-CHALLENGE-v1 "$PR_DIFF_SHA" "$HW_TREE_OID" "$CLASS")

# val(i) := first 8 hex chars of sha256("<challenge>:<i>"); decimal for bash arithmetic
val() { printf '%s:%d' "$CHALLENGE" "$1" | sha256sum | cut -c1-8; }
V0=$((16#$(val 0))); V1=$((16#$(val 1))); V2=$((16#$(val 2))); V3=$((16#$(val 3)))
PREFILL=$(( (3072 + V0 % 2048) / 256 * 256 ))     # rounded down to a multiple of 256
DECODE=$(( 128 + V1 % 128 ))
CTX=$(( 32768 + (V2 % 5) * 16384 ))

WORDLIST=hardware/wordlist.txt
[ -f "$WORDLIST" ] || die 11 "$WORDLIST not found (it is part of the ledger)"
WORDLIST_SHA=$(sha256sum "$WORDLIST" | cut -d' ' -f1)
TOTAL_WORDS=$(grep -c '' "$WORDLIST")
VOCAB_OFF=$(( V3 % TOTAL_WORDS ))
PROMPT_WORDS=$(( (PREFILL * 6 + 4) / 5 ))         # ceil(prefill_tokens * 6 / 5)

# prompt = wordlist lines [off, off+words), one per line; past the end it wraps to line 1 (the only
# behaviour defined for every offset; hwverify rebuilds the same bytes and compares prompt_sha256)
if (( VOCAB_OFF + PROMPT_WORDS <= TOTAL_WORDS )); then
  sed -n "$((VOCAB_OFF + 1)),$((VOCAB_OFF + PROMPT_WORDS))p" "$WORDLIST" > "$TMP/prompt.txt"
else
  head_n=$(( PROMPT_WORDS - (TOTAL_WORDS - VOCAB_OFF) ))
  { sed -n "$((VOCAB_OFF + 1)),${TOTAL_WORDS}p" "$WORDLIST"
    sed -n "1,${head_n}p" "$WORDLIST"; } > "$TMP/prompt.txt"
fi
PROMPT_SHA=$(sha256sum "$TMP/prompt.txt" | cut -d' ' -f1)

if (( DRY )); then
  echo "challenge:     $CHALLENGE"
  echo "pr_diff_sha256: $PR_DIFF_SHA"
  echo "ledger_commit:  $LEDGER_COMMIT"
  echo "hw_tree_oid:    $HW_TREE_OID"
  echo "params: prefill_tokens=$PREFILL decode_tokens=$DECODE ctx_tokens=$CTX vocab_offset=$VOCAB_OFF"
  echo "        prompt_words=$PROMPT_WORDS runs=$RUNS prompt_sha256=$PROMPT_SHA"
  echo "class:          $CLASS (class check and bench are skipped by --dry-run)"
  echo "model:          $MODEL (the posture this submission attests; recorded in the bundle)"
  exit 0
fi

# ---- hardware evidence (§5) ------------------------------------------------------------------------
# rocminfo orders each agent's fields with Marketing Name before Device Type, so a field is this agent's
# only between an Agent header and the next one; the awk resets on the header and keeps the first GPU.
# The `|| true` guards keep rocm-smi's non-zero low-power-state exit (a warning, not an error) from
# killing the probe under pipefail; empty extractions are rejected right below.
GPU_NAME=$(rocminfo | awk '/^Agent [0-9]+/{name=""}
  /Marketing Name:/{sub(/^ *Marketing Name: */,""); sub(/[ \t]+$/,""); name=$0}
  /Device Type: *GPU/ && name != "" {print name; exit}') || true
GPU_CU=$(rocminfo | awk '/^Agent [0-9]+/{gpu=0}
  /Device Type: *GPU/{gpu=1}
  gpu && /Compute Unit:/{sub(/^ *Compute Unit: */,""); sub(/[ \t]+$/,""); print; exit}') || true
GPU_SIMD=$(rocminfo | awk '/^Agent [0-9]+/{gpu=0}
  /Device Type: *GPU/{gpu=1}
  gpu && /SIMDs per CU:/{sub(/^ *SIMDs per CU: */,""); sub(/[ \t]+$/,""); print; exit}') || true
GPU_GFX=$(rocm-smi --showproductname 2>/dev/null | sed -nE 's/.*GFX Version:[ \t]*([a-z0-9]+).*/\1/p' || true)
[ -n "$GPU_NAME" ] && [ -n "$GPU_GFX" ] && [ -n "$GPU_CU" ] \
  || die 1 "no ROCm GPU visible (rocminfo/rocm-smi found nothing usable)"

PCI_BUS=$(rocm-smi --showbus 2>/dev/null | sed -nE 's/.*PCI Bus:[ \t]*([0-9A-Fa-f:.]+).*/\1/p' || true)
VRAM=$(cat "/sys/bus/pci/devices/${PCI_BUS,,}/mem_info_vram_total" 2>/dev/null) \
  || VRAM=$(find /sys/class/drm -path '*/device/mem_info_vram_total' -exec cat {} \; 2>/dev/null | sort -rn | head -1)
[ -n "${VRAM:-}" ] || die 11 "mem_info_vram_total not readable (amdgpu sysfs missing?)"

# PCIe link capability vs current state: bounds the DMA demand implied by prefill tok/s (§5). The
# protocol's table names lspci -vv, but LnkCap/LnkSta live in config space past the 64 bytes a plain
# user may read (root-only on this box); amdgpu's sysfs exposes the same two facts unprivileged.
GPU_SYS=/sys/bus/pci/devices/${PCI_BUS,,}
link_norm() { sed -E 's/^([0-9]+)(\.[0-9]+)? GT\/s.*/\1/; s/^([0-9]+)$/\1/'; }
PCIE_CAP="$( { link_norm < "$GPU_SYS/max_link_speed"; } 2>/dev/null || true)"
PCIE_CAP="${PCIE_CAP}GT/s x$(cat "$GPU_SYS/max_link_width" 2>/dev/null || true)"
PCIE_STA="$( { link_norm < "$GPU_SYS/current_link_speed"; } 2>/dev/null || true)"
PCIE_STA="${PCIE_STA}GT/s x$(cat "$GPU_SYS/current_link_width" 2>/dev/null || true)"
[ -n "$PCIE_CAP" ] && [[ "$PCIE_STA" =~ ^[0-9]+GT/s\ x[0-9]+$ ]] \
  || die 1 "no PCIe link facts under $GPU_SYS (amdgpu sysfs missing?)"

KERNEL=$(uname -r)
AMDGPU=$(cat /sys/module/amdgpu/version 2>/dev/null || echo absent)
ROCM=$(cat /opt/rocm/.info/version 2>/dev/null) || die 1 "/opt/rocm/.info/version not found - is ROCm installed?"
OS=$(grep -o 'PRETTY_NAME="[^"]*"' /etc/os-release | cut -d'"' -f2)
CPU=$(lscpu | awk '/^Model name:/{sub(/^ *Model name: */,""); print; exit}')
CPU_FLAGS=$(lscpu | awk '/^Flags:/{sub(/^ *Flags: */,""); print; exit}')
RAM=$(( $(awk '/^MemTotal:/{print $2}' /proc/meminfo) * 1024 ))

# machine_fp (§3): sha256 over newline-joined lowercased machine facts, first 32 hex chars
machine_fp() {  # args: name gfx cu vram cpu ram
  printf '%s\n%s\n%s\n%s\n%s\n%s' "$1" "$2" "$3" "$4" "$5" "$6" \
    | tr '[:upper:]' '[:lower:]' | sha256sum | cut -c1-32
}
MACHINE_FP=$(machine_fp "$GPU_NAME" "$GPU_GFX" "$GPU_CU" "$VRAM" "$CPU" "$RAM")

# class match before any benching (a probe against the wrong box must stop here, not produce bundles)
CLASSES=hardware/classes/$CLASS.json
[ -f "$CLASSES" ] || die 11 "class file not found: $CLASSES (a new class starts as its own submission)"
jq -e --arg gfx "$GPU_GFX" --argjson cu "$GPU_CU" --argjson vram "$VRAM" \
      '.gfx == $gfx and .cu == $cu and (.vram_bytes_min | not or . <= $vram)' "$CLASSES" >/dev/null \
  || die 15 "this machine ($GPU_GFX, ${GPU_CU} CU, $VRAM B VRAM) does not match class $CLASS - see $CLASSES"

# ---- the engine bench: 7 runs at the derived parameters (§5, §7) ----------------------------------
case $MODEL in
  q38) CFG_CANDIDATES=(serve/strata-swift15-ud.json terminal/serve/strata-swift15-ud.json);;
  q40) CFG_CANDIDATES=(terminal/serve/strata-qwen4.json serve/strata-qwen4.json);;
esac
HW_CFG=""
for p in "${CFG_CANDIDATES[@]}"; do [ -f "$p" ] && { HW_CFG=$p; break; }; done
[ -n "$HW_CFG" ] || die 11 "no serve config for --model $MODEL (looked in: ${CFG_CANDIDATES[*]})"
MODEL_NAME=$(jq -r '.model_name // "strata"' "$HW_CFG")
CFG_LOG=$(jq -r '.log // empty' "$HW_CFG")
[ -n "$CFG_LOG" ] || die 11 "serve config has no log path - the engine's timing lines would be discarded"
ENGINE_EXE=$(jq -r '.exe // ""' "$HW_CFG")
ENGINE_CWD=$(jq -r '.cwd // "."' "$HW_CFG")
ENGINE_PATH="${ENGINE_CWD%/}/${ENGINE_EXE#./}"
[ -x "$ENGINE_PATH" ] \
  || die 11 "engine binary missing: $ENGINE_PATH (build it first - README, step 1)"

# the derived context replaces the shipped --max-context in a copy of the documented config; the copy is
# staged with the bundle so params.cmd stays reproducible from it
mkdir -p "$OUT"
IDX=$(jq '.args | index("--max-context") // -1' serve/strata-swift15-ud.json)
(( IDX >= 0 )) || die 11 "serve config has no --max-context to derive from"
jq --argjson i "$IDX" --arg ctx "$CTX" '.args[$i + 1] = $ctx' serve/strata-swift15-ud.json \
  > "$OUT/bench-config.json"

# the measured environment posture (README "Best settings" / bin/notstrata - the class band assumes it)
ENV_CMD=(env GPU_PINNED_MIN_XFER_SIZE=1048576 STRATA_L3_LOOKAHEAD=0 STRATA_ROUTE_RESIDENT=1.25
         STRATA_ROUTE_RESIDENT_RANKS=6-9 STRATA_MTP_MIN_P=0 STRATA_HIP_PROMPT_F16=1)
ROCBLAS=tools/hip/gfx1030-rocblas-7.2.4.txt   # falls back to the first table that exists, for the record
for t in tools/hip/gfx1030-rocblas-7.2.4.txt \
         tools/hip/gfx1030-rocblas-5.6.0.8d1ae90e.txt \
         tools/hip/gfx1030-rocblas-5.2.0.dabb6df2b98-dirty.txt; do
  if [ -f "$t" ]; then ENV_CMD+=("STRATA_ROCBLAS_TUNING=$t"); ROCBLAS=$t; break; fi
done

pick_port() {  # first port at 23431+ whose connect probe fails: nobody is serving there yet
  local p=23431
  while :; do
    if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then p=$((p + 1)); continue; fi
    echo "$p"; return
  done
}
PORT=$(pick_port)

# one raw HTTP/1.1 conversation with our own server on loopback; converse returns the body or rc 1
converse() {  # args: method path timeout_s [body]
  local method=$1 path=$2 tmo=$3 body=${4:-} out
  exec 3<>"/dev/tcp/127.0.0.1/$PORT" || return 1
  {
    if [ -n "$body" ]; then
      printf '%s %s HTTP/1.1\r\nHost: 127.0.0.1:%s\r\nContent-Type: application/json\r\nContent-Length: %s\r\nConnection: close\r\n\r\n%s' \
        "$method" "$path" "$PORT" "${#body}" "$body" >&3
    else
      printf '%s %s HTTP/1.1\r\nHost: 127.0.0.1:%s\r\nConnection: close\r\n\r\n' \
        "$method" "$path" "$PORT" >&3
    fi
    timeout "$tmo" cat <&3
  } > "$TMP/resp" 2>/dev/null || { exec 3>&- 3<&- || :; return 1; }
  exec 3>&- 3<&- || :
  out=$(cat "$TMP/resp")
  [ -n "$out" ] || return 1
  head -1 <<<"$out" | grep -qE 'HTTP/1\.[01] 2[0-9][0-9]' || return 1
  sed '1,/^\r$/d' <<<"$out"      # strip the response headers
}
loopback() {  # args: deadline_s method path [body-file]; retries until the deadline, then dies
  local deadline=$(( SECONDS + $1 )) method=$2 path=$3 bodyfile=${4:-} body="" out
  [ -n "$bodyfile" ] && body=$(cat "$bodyfile")
  while (( SECONDS < deadline )); do
    if out=$(converse "$method" "$path" "$1" "$body"); then printf '%s' "$out"; return 0; fi
    sleep 2
  done
  die 1 "no answer from 127.0.0.1:$PORT$path within ${1}s"
}

# the engine's own per-request summary line (serve/server.py's ENGINE_REQUEST regex); every number in the
# bundle is read from that line, never computed by this tool
ENGINE_RE='prompt ([0-9]+) tokens = ([0-9]+) reused \+ [0-9]+( of [0-9]+)? read in ([0-9.]+) ms \(([0-9.]+) tok/s\), ([0-9]+) generated in [0-9.]+ ms \(([0-9.]+) tok/s\)'
wait_engine_line() {  # $1 = byte offset in the log; prints "<read_ms> <prompt_tps> <decode_tps>"
  local off=$1 deadline=$(( SECONDS + REQ_TIMEOUT )) line
  while (( SECONDS < deadline )); do
    line=$(tail -c +"$((off + 1))" "$CFG_LOG_ABS" 2>/dev/null | head -50 || true)
    if [[ $line =~ $ENGINE_RE ]]; then
      (( ${BASH_REMATCH[2]} != 0 )) && die 1 "engine reused ${BASH_REMATCH[2]} prompt tokens - the prefill \
was cached and the run is void (was another client talking to this server?)"
      printf '%s %s %s\n' "${BASH_REMATCH[4]}" "${BASH_REMATCH[5]}" "${BASH_REMATCH[7]}"
      return 0
    fi
    sleep 2
  done
  die 1 "engine produced no timing line within ${REQ_TIMEOUT}s (see $CFG_LOG_ABS)"
}

PROMPT_BODY_FILE=$TMP/request.json
jq -Rn --arg model "$MODEL_NAME" --argjson max "$DECODE" --rawfile p "$TMP/prompt.txt" \
   '{model: $model, messages: [{role: "user", content: $p}], max_tokens: $max, stream: false}' \
   > "$PROMPT_BODY_FILE"

CFG_LOG_ABS=$PWD/$CFG_LOG                       # the engine's stderr, per the serve config
mkdir -p "$(dirname "$CFG_LOG_ABS")"
declare -a RAW_PROMPT RAW_DECODE RAW_TTFT
for RUN in $(seq 1 "$RUNS"); do
  LOG=$TMP/server-$RUN.log
  echo "hwprobe: run $RUN/$RUNS on 127.0.0.1:$PORT (prefill=$PREFILL decode=$DECODE ctx=$CTX)" >&2
  setsid "${ENV_CMD[@]}" python3 -m serve.server --engine strata --config "$OUT/bench-config.json" \
      --port "$PORT" >"$LOG" 2>&1 &
  SPID=$!
  cleanup_run() { kill -TERM -- "-$SPID" 2>/dev/null || true
                  sleep 5
                  kill -KILL -- "-$SPID" 2>/dev/null || true
                  wait "$SPID" 2>/dev/null || true; }
  trap 'cleanup_run; rm -rf "$TMP"' EXIT
  loopback "$LOAD_TIMEOUT" GET /health >/dev/null

  OFF=$(stat -c %s "$CFG_LOG_ABS")
  loopback "$REQ_TIMEOUT" POST /v1/chat/completions "$PROMPT_BODY_FILE" >/dev/null
  LINE=$(wait_engine_line "$OFF")
  read -r TTFT PROMPT_TPS DECODE_TPS <<<"$LINE"
  RAW_PROMPT+=("$PROMPT_TPS"); RAW_DECODE+=("$DECODE_TPS"); RAW_TTFT+=("${TTFT%.*}")
  cleanup_run
  trap 'rm -rf "$TMP"' EXIT
done

# ---- bundle (§5 schema), key fingerprint, signature -----------------------------------------------
RAW_JSON=$(jq -n --argjson a "$(printf '%s\n' "${RAW_PROMPT[@]}" | jq -R 'tonumber' | jq -s .)" \
               --argjson b "$(printf '%s\n' "${RAW_DECODE[@]}" | jq -R 'tonumber' | jq -s .)" \
               --argjson t "$(printf '%s\n' "${RAW_TTFT[@]}"   | jq -R 'tonumber' | jq -s .)" \
  '[range(0; 7)] | map({run: (. + 1), prompt_tps: $a[.], decode_tps: $b[.], ttft_ms: $t[.]})')
MEDIAN_JSON=$(jq -n --argjson raw "$RAW_JSON" '{
  prompt_tps: ($raw | map(.prompt_tps) | sort | .[3]),
  decode_tps: ($raw | map(.decode_tps) | sort | .[3]),
  ttft_ms:    ($raw | map(.ttft_ms)    | sort | .[3]) }')

KEY_FP=$(openssl pkey -in "$KEY" -pubout -outform DER 2>/dev/null | sha256sum | cut -c1-32)
case $ROLE in
  submission)   BUNDLE_NAME=submission.json;;
  confirmation) BUNDLE_NAME=confirm-$KEY_FP.json;;
esac
BUNDLE=$OUT/$BUNDLE_NAME

CMD="GPU_PINNED_MIN_XFER_SIZE=1048576 STRATA_L3_LOOKAHEAD=0 STRATA_ROUTE_RESIDENT=1.25 "
CMD+="STRATA_ROUTE_RESIDENT_RANKS=6-9 STRATA_MTP_MIN_P=0 STRATA_HIP_PROMPT_F16=1 "
CMD+="STRATA_ROCBLAS_TUNING=$ROCBLAS "
CMD+="python3 -m serve.server --engine strata --config $OUT/bench-config.json --port $PORT"

jq -n --arg role "$ROLE" --arg class "$CLASS" --arg model "$MODEL" --arg key_fp "$KEY_FP" --arg machine_fp "$MACHINE_FP" \
      --arg github "$GITHUB" --arg ledger "$LEDGER_COMMIT" --arg tree "$HW_TREE_OID" \
      --arg pdsha "$PR_DIFF_SHA" --arg challenge "$CHALLENGE" --arg wlsha "$WORDLIST_SHA" \
      --argjson prefill "$PREFILL" --argjson decode "$DECODE" --argjson ctx "$CTX" \
      --argjson off "$VOCAB_OFF" --arg psha "$PROMPT_SHA" --argjson runs "$RUNS" --arg cmd "$CMD" \
      --arg gname "$GPU_NAME" --arg gfx "$GPU_GFX" --argjson cu "$GPU_CU" --argjson simd "$GPU_SIMD" \
      --argjson vram "$VRAM" --arg pcap "$PCIE_CAP" --arg psta "$PCIE_STA" \
      --arg cpu "$CPU" --arg flags "$CPU_FLAGS" --argjson ram "$RAM" \
      --arg kernel "$KERNEL" --arg amdgpu "$AMDGPU" --arg rocm "$ROCM" --arg os "$OS" \
      --argjson raw "$RAW_JSON" --argjson median "$MEDIAN_JSON" '
  { v: 2, role: $role, class: $class, model: $model, key_fp: $key_fp, machine_fp: $machine_fp,
    github: (if $github == "null" then null else $github end),
    ledger_commit: $ledger, hw_tree_oid: $tree, pr_diff_sha256: $pdsha, challenge: $challenge,
    wordlist_sha256: $wlsha,
    params: { prefill_tokens: $prefill, decode_tokens: $decode, ctx_tokens: $ctx, vocab_offset: $off,
              prompt_sha256: $psha, runs: $runs, cmd: $cmd },
    hw: { gpu: { name: $gname, gfx: $gfx, cu: $cu, simd_per_cu: $simd, vram_bytes: $vram,
                 pcie: { cap: $pcap, sta: $psta } },
          cpu: $cpu, cpu_flags: $flags, ram_bytes: $ram,
          kernel: $kernel, amdgpu: $amdgpu, rocm: $rocm, os: $os },
    bench: { raw: $raw, median: $median } }' > "$BUNDLE"

BUNDLE_SIG="${BUNDLE%.json}.sig"
openssl pkeyutl -sign -inkey "$KEY" -rawin -in "$BUNDLE" -out "$BUNDLE_SIG"
openssl pkey -in "$KEY" -pubout -out "$OUT/pub.pem"

# first run of this key: the identity record tying key_fp to machine_fp (§3, §6); reviewers land it under
# machines/<key_fp>/ together with the bundle
if [ ! -f hardware/machines/$KEY_FP/identity.json ]; then
  jq -n --arg key_fp "$KEY_FP" --arg machine_fp "$MACHINE_FP" --arg utc "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        --arg gname "$GPU_NAME" --arg gfx "$GPU_GFX" --argjson cu "$GPU_CU" --argjson vram "$VRAM" \
        --arg cpu "$CPU" --arg flags "$CPU_FLAGS" --argjson ram "$RAM" \
        --arg kernel "$KERNEL" --arg amdgpu "$AMDGPU" --arg rocm "$ROCM" --arg os "$OS" '
    { v: 1, key_fp: $key_fp, machine_fp: $machine_fp, created: $utc,
      hw: { gpu: { name: $gname, gfx: $gfx, cu: $cu, vram_bytes: $vram },
            cpu: $cpu, cpu_flags: $flags, ram_bytes: $ram,
            kernel: $kernel, amdgpu: $amdgpu, rocm: $rocm, os: $os } }' \
    > "$OUT/identity.json"
  openssl pkeyutl -sign -inkey "$KEY" -rawin -in "$OUT/identity.json" -out "$OUT/identity.sig"
  echo "hwprobe: first-seen key $KEY_FP - identity.json written for machines/$KEY_FP/" >&2
fi

printf '%s\n%s\n' "$BUNDLE" "$BUNDLE_SIG"
