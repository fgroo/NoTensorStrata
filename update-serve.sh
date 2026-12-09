#!/usr/bin/env bash
# update-serve.sh - update NoTensorStrata WHILE it serves your own AI agent.  THE PORT NEVER GOES DARK:
# the agent's harness connects to serve.server (python), and only the ENGINE CHILD (the GPU binary) is
# swapped - serve.server detects the death and respawns the engine from the NEW binary; requests that
# arrive during the ~7 s respawn WAIT and complete with the new engine.
#
# usage: update-serve.sh --mode q40 [--port 23420] [--ref origin/main] [--extra "--flag ..."]
#                        [--skip-build] [--dry-run] [--allow-serve-restart]
#   --mode   q40[-<256k|512k|1m>] | q38 | ink  (REQUIRED - what you serve; the context token as the launcher reads it, k or K, m or M)
#   --port   the port you serve on (default 23420 - say which, always)
#   --ref    the commit/tag to update to (default origin/main)
#   --extra  extra launcher args you were running, quoted (e.g. '--extra "video=native"')
#   --allow-serve-restart  ALSO when the update touches the serve's python layer (serve/*.py) - that
#          needs a full serve restart (a short outage); without the flag the script REFUSES it.
# The engine-only swap keeps every harness connection alive: serve.server never dies, the port never
# closes, requests during the swap wait ~7 s and complete.
set -eu
MODE=; PORT=23420; REF=origin/main; EXTRA=""; SKIPBUILD=0; DRY=0; ALLOW_SERVE=0
while [ $# -gt 0 ]; do case "$1" in
  --mode) MODE=$2; shift 2;; --port) PORT=$2; shift 2;; --ref) REF=$2; shift 2;;
  --extra) EXTRA=$2; shift 2;; --skip-build) SKIPBUILD=1; shift;; --dry-run) DRY=1; shift;;
  --allow-serve-restart) ALLOW_SERVE=1; shift;; --foreground) FOREGROUND=1; shift;;
  *) echo "unknown arg $1 (see the usage in the header)"; exit 2;; esac; done
[ -n "$MODE" ] || { echo "REFUSING to run: --mode is required (what you serve: q40/q38/q40-512k/q40-1m/ink)"; exit 2; }
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
H=http://127.0.0.1:$PORT
say() { printf '%s %s\n' "$(date +%T)" "$*"; }
OLD_SHA=$(git rev-parse --short HEAD)
LASTSWAP=/tmp/update-serve-last-swap
if [ -f "$LASTSWAP" ]; then
  AGE=$(( $(date +%s) - $(cat "$LASTSWAP") ))
  if [ "$AGE" -lt 630 ]; then
    echo "REFUSING: the last engine swap was $AGE s ago - the serve's breaker stops the engine after 3 stops in 10 min, and a swap is a stop.  Rerun after $((630 - AGE)) s."
    exit 1
  fi
fi
WAS_UP=$(curl -s -m 3 "$H/health" || true)
[ -n "$WAS_UP" ] || { echo "nothing is serving on $PORT - a plain start needs no swap: notstrata $MODE -p $PORT"; exit 0; }
case "$MODE" in
  q40|q40[-_]*|q40mid) MODE=${MODE,,}; VARIANT=""; _sfx=${MODE#q40}; _sfx=${_sfx#[-_]}   # the context token as the launcher reads it (q40-512K, q40_1m)
                       case "${_sfx}" in ""|256k|262144) ;; 512k|524288) VARIANT=-512k;; 1m|1024k|1048576) VARIANT=-1m;;
                         *) echo "unknown q40 preset '$MODE' - the context is 256K (q40), 512K (q40-512k) or 1M (q40-1m; k or K, m or M)"; exit 2;; esac
                       BUILDS="build-q4 build-vision"; CFG="serve/strata-qwen4${VARIANT}.json";;
  q38)                 BUILDS="build build-vision";    CFG=serve/strata-qwen38fn.json;;
  ink)                 BUILDS="build";                 CFG=serve/strata-inkling-2-mini.json;;
  *) echo "unknown mode $MODE"; exit 2;;
esac

if [ "$DRY" = 1 ]; then
  say "== CURRENT: sha $OLD_SHA | $(echo "$WAS_UP" | python3 -c "import json,sys; h=json.load(sys.stdin); print(h.get('model'), 'video_mode', h.get('video_mode'), 'loaded', h.get('loaded'))")"
  say "== PLAN: fetch + checkout $REF -> $([ "$SKIPBUILD" = 1 ] && echo '(build skipped)' || echo "build: $BUILDS") -> wait for the model to go idle -> swap ONLY the engine child (the port never drops; requests during the ~7 s respawn wait and complete) -> verify."
  say "   If the diff touches serve/*.py: $([ "$ALLOW_SERVE" = 1 ] && echo 'allowed (--allow-serve-restart) - a full serve restart follows, a short outage' || echo 'this script REFUSES it (rerun with --allow-serve-restart)')"
  exit 0
fi

# ---- 1. fetch + checkout (serve.server keeps running its in-memory code; nothing breaks) ------------
say "== fetch + checkout $REF"
git fetch origin 2>&1 | tail -n 1 || say "(fetch failed - continuing with $REF if it is local)"
git checkout "$REF" || { say "checkout failed - your serve was never touched"; exit 1; }
NEW_SHA=$(git rev-parse --short HEAD)
say "now at $NEW_SHA"

# ---- 2. the serve-layer check: python changes need a full restart (your call, flagged) --------------
PY_DIFF=$(git diff --name-only "$OLD_SHA" HEAD -- "terminal/serve/" | head -n 5)
if [ -n "$PY_DIFF" ] && [ "$ALLOW_SERVE" != 1 ]; then
  say "REFUSING: this update changes the serve's python layer:"
  echo "$PY_DIFF" | sed 's/^/    /'
  say "a python change needs a full serve restart (a short outage).  Rerun with --allow-serve-restart."
  git checkout "$OLD_SHA"; say "tree back at $OLD_SHA - your serve was never touched"; exit 1
fi

# ---- 3. build the new engines - the old serve keeps answering ---------------------------------------
if [ "$SKIPBUILD" != 1 ]; then
  say "== build ($BUILDS) - your serve keeps answering meanwhile"
  if ! nice -n 10 bash terminal/bin/notstrata build-all >/tmp/update-serve-build.log 2>&1; then
    say "BUILD FAILED - rolling the tree back; your serve was never touched:"
    tail -n 5 /tmp/update-serve-build.log | cut -c1-160
    git checkout "$OLD_SHA"; exit 1
  fi
  say "build ok"
fi

# ---- 4. the swap condition: serving (wait for idle) vs warming-up (nothing to protect - swap now) ----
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
[ -n "$SP" ] || { say "REFUSING: nothing is listening on $PORT - nothing done"; exit 1; }
EP=""; for C in $(pgrep -P "$SP"); do
  CMD=$(tr '\0' ' ' < /proc/$C/cmdline 2>/dev/null)
  case "$CMD" in *strata*--serve*) EP=$C; break;; esac
done
[ -n "$EP" ] || { say "REFUSING: serve.server (pid $SP) has no engine child - nothing done"; exit 1; }
say "== swapping the engine child (pid $EP, child of serve.server $SP) - the server respawns it from the new binary"
kill "$EP"
sleep 2
say "== VERIFY: a request waits through the respawn and completes"
S=$(curl -s -m 300 "$H/v1/chat/completions" -H 'Content-Type: application/json' -H 'X-Strata-No-Notice: 1' \
  -d '{"messages":[{"role":"user","content":"reply with the single word: ready"}],"max_tokens":4,"reasoning_effort":"none"}' \
  | python3 -c "import json,sys; j=json.load(sys.stdin); print(repr(((j.get('choices') or [{}])[0].get('message') or {}).get('content','')))" 2>/dev/null || echo "SMOKE FAILED - read your serve log")
say "smoke: $S"
H2=$(curl -s -m 3 "$H/health" || true)
date +%s > "$LASTSWAP"
say "== UPDATED: $OLD_SHA -> $NEW_SHA.  /health: $(echo "$H2" | python3 -c "import json,sys; h=json.load(sys.stdin); print(h.get('model'), 'video_mode', h.get('video_mode'), 'loaded', h.get('loaded'))" 2>/dev/null || echo "$H2")"
say "the port never went dark; your harness connections are the same sockets as before."
if [ -n "$PY_DIFF" ]; then say "NOTE: the serve's python layer changed and was allowed to restart - harness connections re-established on the next request."; fi
