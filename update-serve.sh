#!/usr/bin/env bash
# update-serve.sh - update NoTensorStrata WHILE it serves your own AI agent.  THE PORT NEVER GOES DARK:
# the agent's harness connects to serve.server (python), and only the ENGINE CHILD (the GPU binary) is
# swapped - serve.server detects the death and respawns the engine from the NEW binary; requests that
# arrive during the ~7 s respawn WAIT and complete with the new engine.
#
# usage: update-serve.sh --mode q40 [--port 23420] [--ref origin/main] [--remote origin] [--extra "--flag ..."]
#                        [--skip-build] [--dry-run] [--allow-serve-restart] [--allow-dirty] [--foreground]
#                        [--rebuild-therock] [--therock-subproject <name>] [--therock-src <dir>]
#                        [--therock-build <dir>] [--therock-stage <dir>] [--skip-therock] [--tune]
#   --mode   q40[-<256k|512k|1m>] | q38 | ink | ink-fast | glimmer15[-128k] | nemochonk[-<512k|1m>]  (REQUIRED - what you serve;
#            k or K, m or M; glimmer15 has no 512k/1m: all KV in VRAM)
#   --port   the port you serve on (default 23420; glimmer15 23430, nemochonk 23440 - say which, always)
#   --ref    the commit/tag to update to (default origin/main)
#   --remote git remote to fetch before checkout (default origin)
#   --extra  extra launcher args you were running, quoted (accepted for backwards compatibility; an engine-only
#            swap keeps the live serve.server's existing flags active)
#   --allow-serve-restart  bypass the refusal when the update touches terminal/serve/**/*.py.
#          NOTE: this script still swaps ONLY the engine child - restart serve.server (or run
#          `notstrata stop && notstrata <mode>`) afterwards so the new Python files load.
#   --allow-dirty  allow running when the git working tree has uncommitted changes.
#   --foreground   accepted for backwards compatibility (this script always runs in the foreground).
#   --rebuild-therock           rebuild TheRock from source via strata_control.therock_source_build
#   --therock-subproject <name> incremental TheRock subproject rebuild (e.g. rocBLAS, amd-llvm, hip-clr)
#   --therock-src <dir>         path to TheRock source tree (for patch verify/apply & rebuild)
#   --therock-build <dir>       path to TheRock build tree
#   --therock-stage <dir>       copy built dist/rocm to this staging dir after rebuild
#   --skip-therock              skip TheRock change detection / source rebuild step
#   --tune                      opt-in post-swap autotune run (`notstrata tune --mode <mode> --port <port>`)
# The engine-only swap keeps every harness connection alive: serve.server never dies, the port never
# closes, requests during the swap wait ~7 s and complete.
# Note: hermetic TheRock builds carry DT_RPATH ($ORIGIN/rocm/lib with --bundle-rpath), so the swapped
# engine does not rely on /opt/rocm or rocm-7.2.4 fallbacks (export STRATA_HERMETIC_STRICT=1 to enforce).
set -eu
MODE=; PORT=; REF=origin/main; REMOTE=origin; EXTRA=""; SKIPBUILD=0; DRY=0; ALLOW_SERVE=0; ALLOW_DIRTY=0; FOREGROUND=0
REBUILD_THEROCK=0; THEROCK_SUBPROJECT=""; THEROCK_SRC=""; THEROCK_BUILD=""; THEROCK_STAGE=""; SKIP_THEROCK=0; DO_TUNE=0
while [ $# -gt 0 ]; do case "$1" in
  --mode) MODE=$2; shift 2;; --port) PORT=$2; shift 2;; --ref) REF=$2; shift 2;;
  --remote) REMOTE=$2; shift 2;; --extra) EXTRA=$2; shift 2;; --skip-build) SKIPBUILD=1; shift;;
  --dry-run) DRY=1; shift;; --allow-serve-restart) ALLOW_SERVE=1; shift;;
  --allow-dirty) ALLOW_DIRTY=1; shift;; --foreground) FOREGROUND=1; shift;;
  --rebuild-therock) REBUILD_THEROCK=1; shift;;
  --therock-subproject) THEROCK_SUBPROJECT=$2; REBUILD_THEROCK=1; shift 2;;
  --therock-src) THEROCK_SRC=$2; shift 2;;
  --therock-build) THEROCK_BUILD=$2; shift 2;;
  --therock-stage) THEROCK_STAGE=$2; shift 2;;
  --skip-therock) SKIP_THEROCK=1; shift;;
  --tune) DO_TUNE=1; shift;;
  *) echo "unknown arg $1 (see the usage in the header)"; exit 2;; esac; done
[ -n "$MODE" ] || { echo "REFUSING to run: --mode is required (what you serve: q40/q38/q40-512k/q40-1m/ink/ink-fast/glimmer15/glimmer15-128k/nemochonk/nemochonk-512k/nemochonk-1m)"; exit 2; }
case "$MODE" in
  q40|q40[-_]*|q40mid) MODE=${MODE,,}; VARIANT=""; _sfx=${MODE#q40}; _sfx=${_sfx#[-_]}   # the context token as the launcher reads it (q40-512K, q40_1m)
                       case "${_sfx}" in ""|256k|262144) ;; 512k|524288) VARIANT=-512k;; 1m|1024k|1048576) VARIANT=-1m;;
                         *) echo "unknown q40 preset '$MODE' - the context is 256K (q40), 512K (q40-512k) or 1M (q40-1m; k or K, m or M)"; exit 2;; esac
                       BUILDS="build-qwen4 build-vision"; CFG="terminal/serve/strata-qwen4${VARIANT}.json";;
  q38|q38fn)           BUILDS="build build-vision";       CFG="terminal/serve/strata-qwen38fn.json";;
  ink)                 BUILDS="build";                    CFG="terminal/serve/strata-inkling-2-mini-upstream.json";;
  ink-fast)            BUILDS="build";                    CFG="terminal/serve/strata-inkling-2-mini.json";;
  glimmer15|glimmer15[-_]*)   # the engine families: their own engine build and config template (notstrata glimmer15 / nemochonk)
                       MODE=${MODE,,}; VARIANT=""; _sfx=${MODE#glimmer15}; _sfx=${_sfx#[-_]}
                       case "$_sfx" in ""|32k|32768) ;; 128k|131072) VARIANT=-128k;;
                         *) echo "unknown glimmer15 preset '$MODE' - the context is 32K (glimmer15) or 128K (glimmer15-128k); 512K and 1M are refused: all KV in VRAM, no RAM streaming"; exit 2;; esac
                       BUILDS="build-glimmer"; BUILD_CMD=build-glimmer; CFG="terminal/serve/strata-glimmer15${VARIANT}.json";;
  nemochonk|nemochonk[-_]*)   MODE=${MODE,,}; VARIANT=""; _sfx=${MODE#nemochonk}; _sfx=${_sfx#[-_]}
                       case "$_sfx" in ""|128k|131072) ;; 512k|524288) VARIANT=-512k;; 1m|1024k|1048576) VARIANT=-1m;;
                         *) echo "unknown nemochonk preset '$MODE' - the context is 128K (nemochonk), 512K (nemochonk-512k) or 1M (nemochonk-1m; k or K, m or M)"; exit 2;; esac
                       BUILDS="build-nemochonk"; BUILD_CMD=build-nemochonk; CFG="terminal/serve/strata-nemochonk${VARIANT}.json";;
  *) echo "unknown mode $MODE"; exit 2;;
esac
[ -n "$PORT" ] || case "$MODE" in glimmer15*) PORT=23430;; nemochonk*) PORT=23440;; *) PORT=23420;; esac   # the families' own default ports
BUILD_CMD=${BUILD_CMD:-build-all}   # the Qwen modes build everything (the q38 + q4 engines, the vision tower); a family only its own engine

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
H=http://127.0.0.1:$PORT
say() { printf '%s %s\n' "$(date +%T)" "$*"; }
OLD_SHA=$(git rev-parse --short HEAD)
NEW_SHA=""
OLD_BRANCH=$(git symbolic-ref --quiet --short HEAD || true)
PATCH_NOTES=""
SKIPPED_STAGES=""
add_skipped() {
  local s="$1"
  case ",$SKIPPED_STAGES," in
    *",$s,"*) ;;
    *) SKIPPED_STAGES="${SKIPPED_STAGES:+$SKIPPED_STAGES,}$s";;
  esac
}
rollback_tree() {
  local target="${OLD_BRANCH:-$OLD_SHA}"
  if [ -n "$OLD_BRANCH" ]; then
    git checkout "$OLD_BRANCH" || git checkout "$OLD_SHA"
  else
    git checkout "$OLD_SHA"
  fi
  say "tree back at $target - your serve was never touched"
}
STATE_DIR="${NOTENSOR_STATE_DIR:-$HOME/.notensor}"
mkdir -p "$STATE_DIR"
LASTSWAP="$STATE_DIR/update-serve-last-swap"
BUILD_LOG="$STATE_DIR/update-serve-build.log"
THEROCK_LOG="$STATE_DIR/update-serve-therock.log"
STATUS_MOD="$ROOT/terminal/strata_control/update_status.py"
emit_status() {
  local st="$1" detail="$2" sub="${3:-}" pct="${4:-}" err="${5:-}" show="${6:-1}"
  [ -f "$STATUS_MOD" ] || return 0
  local -a args=(
    set --state-dir "$STATE_DIR" --state "$st" --detail "$detail"
    --mode "$MODE" --port "$PORT" --old-sha "$OLD_SHA" --pid "$$"
  )
  [ -n "$NEW_SHA" ] && args+=(--new-sha "$NEW_SHA")
  [ -n "$sub" ] && args+=(--subproject "$sub")
  [ -n "$pct" ] && args+=(--progress "$pct")
  [ -n "$PATCH_NOTES" ] && args+=(--patch-notes "$PATCH_NOTES")
  [ -n "$SKIPPED_STAGES" ] && args+=(--skipped "$SKIPPED_STAGES")
  [ -n "$err" ] && args+=(--error "$err")
  PYTHONPATH="$ROOT/terminal" python3 -m strata_control.update_status "${args[@]}" >/dev/null 2>&1 || true
  if [ "$show" = "1" ]; then
    PYTHONPATH="$ROOT/terminal" python3 -m strata_control.update_status show --state-dir "$STATE_DIR" --ascii 2>/dev/null || true
  fi
}
fail_status() {
  local msg="$1" do_rb="${2:-0}"
  say "$msg"
  [ "$do_rb" = "1" ] && rollback_tree
  emit_status FAILED "$msg" "" "" "$msg" 1
  exit 1
}
extract_patch_notes() {
  local ref="$1" raw note
  raw=$(git log -1 --format=%B "$ref" 2>/dev/null || true)
  note=$(printf '%s\n' "$raw" | sed -n 's/^Notes: //p' | head -n 1)
  [ -n "$note" ] || note=$(printf '%s\n' "$raw" | head -n 1)
  printf '%s' "$note"
}
detect_rocblas_hash() {
  [ -f "$ROOT/therock.lock.json" ] || return 0
  python3 -c 'import json; d=json.load(open("therock.lock.json")); print((d.get("source") or {}).get("rocm_libraries_commit","") or (d.get("expected_versions") or {}).get("rocblas",""))' 2>/dev/null || true
}

if [ -f "$LASTSWAP" ]; then
  AGE=$(( $(date +%s) - $(cat "$LASTSWAP") ))
  if [ "$AGE" -lt 630 ]; then
    echo "REFUSING: the last engine swap was $AGE s ago - the serve's breaker stops the engine after 3 stops in 10 min, and a swap is a stop.  Rerun after $((630 - AGE)) s."
    exit 1
  fi
fi
WAS_UP=$(curl -s -m 3 "$H/health" || true)
[ -n "$WAS_UP" ] || { echo "nothing is serving on $PORT - a plain start needs no swap: notstrata $MODE -p $PORT"; exit 0; }
if [ -n "$EXTRA" ]; then
  say "NOTE: --extra '$EXTRA' accepted (engine-only swap preserves the running serve.server's existing flags)."
fi
if [ "$FOREGROUND" = 1 ]; then
  say "NOTE: --foreground accepted (update-serve.sh runs in the foreground)."
fi

if [ "$DRY" = 1 ]; then
  say "== CURRENT: sha $OLD_SHA${OLD_BRANCH:+ ($OLD_BRANCH)} | $(echo "$WAS_UP" | python3 -c "import json,sys; h=json.load(sys.stdin); print(h.get('model'), 'video_mode', h.get('video_mode'), 'loaded', h.get('loaded'))")"
  say "== PLAN: PULL -> CFG -> THEROCK -> BUILD -> TUNE -> WARMUP -> READY"
  say "   fetch $REMOTE + checkout $REF -> migrate configs (backup-safe) -> $([ "$SKIP_THEROCK" = 1 ] && echo 'therock: skipped' || ([ "$REBUILD_THEROCK" = 1 ] && echo "therock: rebuild${THEROCK_SUBPROJECT:+ ($THEROCK_SUBPROJECT)}" || echo 'therock: check diff')) -> $([ "$SKIPBUILD" = 1 ] && echo '(build skipped)' || echo "build: $BUILDS") -> $([ "$DO_TUNE" = 1 ] && echo 'tune: enabled (--tune)' || echo 'tune: skipped') -> wait for idle -> swap ONLY the engine child -> smoke verify."
  say "   Config template: $CFG | state dir: $STATE_DIR"
  say "   If the diff touches terminal/serve/**/*.py: $([ "$ALLOW_SERVE" = 1 ] && echo 'refusal bypassed (--allow-serve-restart); restart serve.server afterwards to load the new Python code' || echo 'this script REFUSES it (rerun with --allow-serve-restart)')"
  PLAN_TR=$(git diff --name-only "$OLD_SHA" "$REF" -- therock.lock.json terminal/tools/hip/therock-patches terminal/strata_control/therock_source_build.py 2>/dev/null | head -n 5 || true)
  if [ -n "$PLAN_TR" ]; then
    say "   TheRock/patch changes detected in $REF:"
    echo "$PLAN_TR" | sed 's/^/      /'
    if [ "$REBUILD_THEROCK" != 1 ] && [ "$SKIP_THEROCK" != 1 ]; then
      say "   NOTE: rerun with --rebuild-therock [--therock-subproject rocBLAS] or fetch dist via: python3 -m strata_control.build_therock --fetch-archive ..."
    fi
  fi
  if [ -n "$(git status --porcelain)" ]; then
    say "   Working tree is DIRTY: $([ "$ALLOW_DIRTY" = 1 ] && echo 'bypassed (--allow-dirty)' || echo 'real run REFUSES it (commit/stash or pass --allow-dirty)')"
  fi
  if [ -f "$ROOT/terminal/strata_control/config_migrate.py" ]; then
    PYTHONPATH="$ROOT/terminal" python3 -m strata_control.config_migrate --state-dir "$STATE_DIR" --tools-hip-dir "$ROOT/terminal/tools/hip" --check || true
  fi
  exit 0
fi

# ---- 0. refuse dirty working tree before checkout ----------------------------------------------------
if [ "$ALLOW_DIRTY" != 1 ] && [ -n "$(git status --porcelain)" ]; then
  say "REFUSING: working tree has uncommitted changes - commit/stash them or rerun with --allow-dirty"
  exit 1
fi

# ---- 1. PULLING: fetch + checkout (serve.server keeps running its in-memory code; nothing breaks) ----
PATCH_NOTES=$(extract_patch_notes "$REF")
emit_status PULLING "fetching $REMOTE and checking out $REF" "" 10 "" 1
say "== fetch $REMOTE + checkout $REF"
git fetch "$REMOTE" 2>&1 | tail -n 1 || say "(fetch failed - continuing with $REF if it is local)"
PATCH_NOTES=$(extract_patch_notes "$REF")
git checkout "$REF" || fail_status "checkout failed - your serve was never touched" 0
NEW_SHA=$(git rev-parse --short HEAD)
PATCH_NOTES=$(extract_patch_notes HEAD)
say "now at $NEW_SHA"

# ---- 2. the serve-layer check: python changes need a separate serve restart --------------------------
PY_DIFF=$(git diff --name-only "$OLD_SHA" HEAD -- ":(glob)terminal/serve/**/*.py" | head -n 5 || true)
if [ -n "$PY_DIFF" ] && [ "$ALLOW_SERVE" != 1 ]; then
  echo "$PY_DIFF" | sed 's/^/    /'
  fail_status "REFUSING: update changes terminal/serve/**/*.py (rerun with --allow-serve-restart)" 1
fi

THEROCK_DIFF=$(git diff --name-only "$OLD_SHA" HEAD -- therock.lock.json terminal/tools/hip/therock-patches terminal/strata_control/therock_source_build.py 2>/dev/null | head -n 10 || true)
HIP_DIFF=$(git diff --name-only "$OLD_SHA" HEAD -- therock.lock.json terminal/tools/hip 2>/dev/null | head -n 10 || true)

# ---- 2b. CONFIG: backup-safe config migration + stale autotune archival ------------------------------
if [ -f "$ROOT/terminal/strata_control/config_migrate.py" ]; then
  emit_status CONFIG "migrating configs in $STATE_DIR" "" 22 "" 1
  say "== migrate configs in $STATE_DIR (creates .bak-migrate-* before any change)"
  CM_ARGS=(--state-dir "$STATE_DIR" --tools-hip-dir "$ROOT/terminal/tools/hip" --apply --quiet-ok)
  if [ -n "$HIP_DIFF" ]; then
    RB_HASH=$(detect_rocblas_hash)
    CM_ARGS+=(--archive-stale-autotune --current-engine-sha "$NEW_SHA")
    [ -n "$RB_HASH" ] && CM_ARGS+=(--current-rocblas-hash "$RB_HASH")
    say "  [note] therock.lock.json or terminal/tools/hip changed - archiving mismatched autotune profiles"
  fi
  PYTHONPATH="$ROOT/terminal" python3 -m strata_control.config_migrate "${CM_ARGS[@]}" || say "  [warn] config migration reported an error (continuing)"
else
  add_skipped CONFIG
fi

# ---- 2c. THEROCK: optional pinned patch verify/apply & source rebuild --------------------------------
if [ "$SKIP_THEROCK" = 1 ]; then
  add_skipped THEROCK
  say "== therock skipped (--skip-therock)"
elif [ "$REBUILD_THEROCK" = 1 ]; then
  TR_SUB="${THEROCK_SUBPROJECT:-full}"
  emit_status THEROCK "rebuilding TheRock ($TR_SUB)" "$TR_SUB" 40 "" 1
  if [ ! -f "$ROOT/terminal/strata_control/therock_source_build.py" ]; then
    fail_status "THEROCK REBUILD FAILED - terminal/strata_control/therock_source_build.py missing" 1
  fi
  if [ -n "$THEROCK_SRC" ]; then
    say "== verifying & applying pinned TheRock patches in $THEROCK_SRC"
    if ! PYTHONPATH="$ROOT/terminal" python3 -m strata_control.therock_source_build \
        --repo-root "$ROOT" --source-dir "$THEROCK_SRC" --verify-patches --apply-patches >>"$THEROCK_LOG" 2>&1; then
      tail -n 5 "$THEROCK_LOG" | cut -c1-160 || true
      fail_status "THEROCK PATCH VERIFY/APPLY FAILED - rolling back (log: $THEROCK_LOG)" 1
    fi
  fi
  TR_ARGS=(--repo-root "$ROOT")
  [ -n "$THEROCK_SRC" ] && TR_ARGS+=(--source-dir "$THEROCK_SRC")
  [ -n "$THEROCK_BUILD" ] && TR_ARGS+=(--build-dir "$THEROCK_BUILD")
  [ -n "$THEROCK_STAGE" ] && TR_ARGS+=(--stage-dist "$THEROCK_STAGE")
  [ -n "$THEROCK_SUBPROJECT" ] && TR_ARGS+=(--subproject "$THEROCK_SUBPROJECT")
  say "== TheRock source build ($TR_SUB) (log: $THEROCK_LOG)"
  if ! nice -n 10 env PYTHONPATH="$ROOT/terminal" python3 -m strata_control.therock_source_build "${TR_ARGS[@]}" >>"$THEROCK_LOG" 2>&1; then
    tail -n 5 "$THEROCK_LOG" | cut -c1-160 || true
    fail_status "THEROCK BUILD FAILED ($TR_SUB) - rolling back (log: $THEROCK_LOG)" 1
  fi
  say "therock ok ($TR_SUB)"
elif [ -n "$THEROCK_DIFF" ]; then
  add_skipped THEROCK
  say "NOTE: TheRock/patch files changed in this update:"
  echo "$THEROCK_DIFF" | sed 's/^/    /'
  say "  Fetch the matching dist (python3 -m strata_control.build_therock --fetch-archive ...)"
  say "  or rerun with --rebuild-therock [--therock-subproject rocBLAS --therock-src <dir> --therock-build <dir>]."
else
  add_skipped THEROCK
fi

# ---- 3. BUILDING: compile the new engines - the old serve keeps answering ----------------------------
if [ "$SKIPBUILD" = 1 ]; then
  add_skipped BUILDING
  say "== build skipped (--skip-build)"
else
  emit_status BUILDING "building $BUILDS" "$BUILD_CMD" 65 "" 1
  say "== build ($BUILDS) - your serve keeps answering meanwhile (log: $BUILD_LOG)"
  if ! nice -n 10 bash terminal/bin/notstrata "$BUILD_CMD" >"$BUILD_LOG" 2>&1; then
    tail -n 5 "$BUILD_LOG" | cut -c1-160 || true
    fail_status "BUILD FAILED - rolling the tree back; your serve was never touched" 1
  fi
  say "build ok"
fi

if [ "$DO_TUNE" != 1 ]; then
  add_skipped TUNING
fi

# ---- 4. WARMING_UP: wait for idle (or immediate swap if still loading) -------------------------------
emit_status WARMING_UP "waiting for idle and swapping engine" "" 85 "" 1
LOADED_NOW=$(curl -s -m 3 "$H/health" | python3 -c "import json,sys; print(json.load(sys.stdin).get('loaded'))" 2>/dev/null || echo False)
if [ "$LOADED_NOW" != "True" ]; then
  say "the engine is warming up (loaded: false) - nothing is being served yet: swapping NOW, the load continues with the new binary"
else
  say "== serving - waiting for the model to go idle (max 45 s; an in-flight reply finishes first)"
  STABLE=0; WAITED=0
  while [ "$WAITED" -lt 45 ]; do
    M=$(curl -s -m 2 "$H/metrics" || true)
    ST=$(echo "$M" | python3 -c "import json,sys; m=json.load(sys.stdin); l=m.get('live',{}); print(l.get('state','?'))" 2>/dev/null || echo "down")
    if [ "$ST" = "idle" ] || [ "$ST" = "down" ]; then STABLE=$((STABLE+1)); else STABLE=0; fi
    if [ "$STABLE" -ge 3 ]; then say "  idle confirmed (${WAITED}s)"; break; fi
    sleep 1; WAITED=$((WAITED+1))
  done
fi

# ---- 5. THE SWAP: kill only the engine child; serve.server respawns it from the new binary ------------
SP=$(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -n 1 | cut -d= -f2)
[ -n "$SP" ] || fail_status "REFUSING: nothing is listening on $PORT - nothing done" 0
EP=""; for C in $(pgrep -P "$SP"); do
  CMD=$(tr '\0' ' ' < /proc/$C/cmdline 2>/dev/null)
  case "$CMD" in *strata*--serve*) EP=$C; break;; esac
done
[ -n "$EP" ] || fail_status "REFUSING: serve.server (pid $SP) has no engine child - nothing done" 0
say "== swapping the engine child (pid $EP, child of serve.server $SP) - the server respawns it from the new binary"
kill "$EP"
sleep 2
emit_status WARMING_UP "warming up & loading new engine" "" 92 "" 0
say "== VERIFY: a request waits through the respawn and completes"
SMOKE_RAW=$(curl -sS -m 300 "$H/v1/chat/completions" -H 'Content-Type: application/json' -H 'X-Strata-No-Notice: 1' \
  -d '{"messages":[{"role":"user","content":"reply with the single word: ready"}],"max_tokens":4,"reasoning_effort":"none"}' 2>/dev/null || true)
SMOKE_OK=0
if S=$(printf '%s' "$SMOKE_RAW" | python3 -c "
import json, sys
raw = sys.stdin.read().strip()
if not raw:
    raise SystemExit(1)
j = json.loads(raw)
if not isinstance(j, dict) or j.get('error'):
    raise SystemExit(1)
choices = j.get('choices')
if not isinstance(choices, list) or not choices:
    raise SystemExit(1)
msg = (choices[0] or {}).get('message') or {}
content = msg.get('content', '')
if not isinstance(content, str) or not content.strip():
    raise SystemExit(1)
print(repr(content))
" 2>/dev/null); then
  SMOKE_OK=1
else
  S="SMOKE FAILED - read your serve log"
fi
say "smoke: $S"
if [ "$SMOKE_OK" != 1 ] || [ -z "$S" ] || [ "$S" = "''" ] || [ "$S" = '""' ] || [[ "$S" == *SMOKE\ FAILED* ]]; then
  emit_status FAILED "post-swap smoke test failed" "" "" "smoke test failed; check serve log" 1
  say "ERROR: post-swap smoke test failed; NOT recording $LASTSWAP and NOT reporting UPDATED. Check your serve log."
  exit 1
fi

# ---- 6. optional post-swap autotune (--tune) ----------------------------------------------------------
if [ "$DO_TUNE" = 1 ]; then
  emit_status TUNING "running opt-in autotune" "" 96 "" 1
  say "== autotune (--tune): running notstrata tune --mode $MODE --port $PORT"
  bash terminal/bin/notstrata tune --mode "$MODE" --port "$PORT" || say "  [warn] autotune returned non-zero (serve remains up)"
fi

H2=$(curl -s -m 3 "$H/health" || true)
date +%s > "$LASTSWAP"
emit_status READY "update complete ($OLD_SHA -> $NEW_SHA)" "" 100 "" 1
say "== UPDATED: $OLD_SHA -> $NEW_SHA.  /health: $(echo "$H2" | python3 -c "import json,sys; h=json.load(sys.stdin); print(h.get('model'), 'video_mode', h.get('video_mode'), 'loaded', h.get('loaded'))" 2>/dev/null || echo "$H2")"
say "the port never went dark; your harness connections are the same sockets as before."
if [ -n "$PY_DIFF" ]; then say "NOTE: terminal/serve/**/*.py changed; only the engine child was swapped. Restart serve.server (notstrata stop && notstrata $MODE -p $PORT) to load the new Python code."; fi
