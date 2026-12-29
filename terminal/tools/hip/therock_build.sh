#!/bin/bash
# therock_build.sh - build & probe the engine hermetically against the pinned TheRock tree.
#
#   terminal/tools/hip/therock_build.sh [THEROCK_DIR] [BUILD_DIR] [--probe [PORT]] [--arch ARCHS]
#     THEROCK_DIR  an unpacked TheRock tree (default: resolved from therock.lock.json / NOTENSOR_THEROCK_ROOT / NOTENSOR_THEROCK_BASE)
#     BUILD_DIR    CMake build dir (default: terminal/qwen4_lite_therock)
#     --probe      after the build: start a serve from THAT binary (NOTENSOR_QWEN4_ENGINE), run the gates, stop it
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TERMINAL=$(cd "$HERE/../.." && pwd); ROOT=$(cd "$TERMINAL/.." && pwd)
THEROCK=""; BUILD=""; PROBE=0; PORT=23430; ARCHS=""
prev=""
pos=()
for a in "$@"; do
  case "$prev" in --arch) ARCHS=$a; prev=""; continue;; esac
  case "$a" in
    --probe) PROBE=1;;
    --arch) prev=$a;;
    -*) ;;
    *) pos+=("$a");;
  esac
done
if [ "${#pos[@]}" -ge 1 ]; then THEROCK=${pos[0]}; fi
if [ "${#pos[@]}" -ge 2 ]; then BUILD=${pos[1]}; fi
if [ "${#pos[@]}" -ge 3 ]; then PORT=${pos[2]}; fi
[ -n "$ARCHS" ] || ARCHS=${STRATA_HIP_ARCHS:-}
[ -n "$BUILD" ] || BUILD="$TERMINAL/qwen4_lite_therock"

BUILD_ARGS=(--repo-root "$ROOT" --build --profile q4_lite --build-dir "$BUILD" --jobs "${STRATA_BUILD_JOBS:-8}" --verify)
[ -n "$THEROCK" ] && BUILD_ARGS+=(--root "$THEROCK")
[ -n "$ARCHS" ] && BUILD_ARGS+=(--arch "$ARCHS")

PYTHONPATH="$TERMINAL" python3 -m strata_control.build_therock "${BUILD_ARGS[@]}"
echo "--- built: $("$BUILD/strata" --version 2>&1 | head -1) ---"
if [ "$PROBE" = 1 ]; then
  if [ -z "$THEROCK" ]; then
    THEROCK=$(PYTHONPATH="$TERMINAL" python3 -m strata_control.therock --json | python3 -c "import json,sys; print(json.load(sys.stdin)['stack']['root'])")
  fi
  VER=$(basename "$THEROCK")
  OUT="$ROOT/docs/dev-log/benches/therock-probe/$VER"; mkdir -p "$OUT"
  LOCK=${STRATA_GPU_LOCK:-$ROOT/.gpu-lock}
  [ -f "$LOCK" ] && { echo "GPU locked: $(cat "$LOCK")" >&2; exit 3; }
  echo "$(date +%H:%M) therock probe of $VER on $PORT" > "$LOCK"
  start_serve() {   # start_serve <log> [extra env...]: hermetic binary with strict origin checks
    local log=$1; shift
    ( cd "$TERMINAL" && env -u LD_LIBRARY_PATH -u HSA_OVERRIDE_GFX_VERSION "$@" \
      NOTENSOR_THEROCK_ROOT="$THEROCK" ROCM_HOME="$THEROCK" STRATA_ROCM_TRACE=1 STRATA_HERMETIC_STRICT=1 \
      STRATA_ROCBLAS_TUNING="$TERMINAL/tools/hip" NOTENSOR_QWEN4_ENGINE="$BUILD/strata" NOTENSOR_RELEASE_NOTICE=0 \
      setsid nohup ./bin/notstrata q40 -p "$PORT" > "$log" 2>&1 & )
    for i in $(seq 1 200); do curl -s --max-time 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"' && return 0; sleep 3; done
    return 1
  }
  if ! start_serve "$OUT/serve.log"; then
    # classify the failure (docs/guides/WINDOWS.md §5 / the ROCm-10 crash plan): userspace runtime vs kernel driver
    echo "serve from the TheRock build never got READY - classifying:" >&2
    dmesg -T 2>/dev/null | grep -iE 'amdgpu|kfd|fault|timeout|reset' | tail -12 > "$OUT/dmesg.txt" || true
    [ -s "$OUT/dmesg.txt" ] && { echo "  dmesg (amdgpu/kfd): see $OUT/dmesg.txt - a VM_L2_PROTECTION_FAULT / ring timeout is a KERNEL fault (driver or codegen), not userspace"; grep -iE 'fault|timeout' "$OUT/dmesg.txt" | tail -2 | sed 's/^/    /'; }
    if start_serve "$OUT/serve-sdma0.log" HSA_ENABLE_SDMA=0; then
      echo "  CLASS: gone with HSA_ENABLE_SDMA=0 -> ROCR-Runtime's SDMA copy path on gfx1030; run the probe with SDMA off and report"; SDMA_OFF=1
    elif start_serve "$OUT/serve-blocking.log" HSA_ENABLE_SDMA=0 HIP_LAUNCH_BLOCKING=1 AMD_LOG_LEVEL=3; then
      echo "  CLASS: gone with HIP_LAUNCH_BLOCKING=1 -> a launch-ordering / async race in our kernels or graph capture (see serve-blocking.log)"; SDMA_OFF=1
    else
      echo "  CLASS: userspace crash independent of SDMA and launch blocking - the last kernel in $OUT/serve-blocking.log names it; clean dmesg = ROCR/clr, dirty = codegen/driver"
      tail -20 "$OUT/serve.log" >&2; rm -f "$LOCK"; exit 4
    fi
  fi
  grep -E 'engine started' "$ROOT/logs/strata-qwen4-serve.log" | tail -1 | grep -o "$BUILD/strata" | head -1 | xargs -I{} echo "serve runs {}"
  python3 "$TERMINAL/tools/perf/d16_probe.py" --port "$PORT" --runs 3 > "$OUT/d16.txt" 2>&1 || true
  python3 "$TERMINAL/tools/perf/vision_video_smoke.py" --port "$PORT" --out "$OUT/vision.json" > "$OUT/vision.txt" 2>&1 || true
  python3 "$TERMINAL/tools/perf/longctx_probe.py" --port "$PORT" --mode fresh --ctx 2000,48000 --tokens 64 --greedy --seed "$(date +%s)" --label "therock-$VER" 2>"$OUT/longctx.err" | tee "$OUT/longctx.jsonl" >/dev/null || true
  for p in $(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u); do
    [ "$(cat /proc/$p/comm 2>/dev/null)" = python3 ] || continue
    for c in $(pgrep -P "$p"); do case "$(cat /proc/$c/comm 2>/dev/null)" in strata*) kill "$c" 2>/dev/null;; esac; done
    kill "$p" 2>/dev/null
  done
  sleep 3; rm -f "$LOCK"
  echo "--- results in $OUT ---"; cat "$OUT/d16.txt"; grep VERDICT "$OUT/vision.txt"; grep fresh_ "$OUT/longctx.err"
fi
