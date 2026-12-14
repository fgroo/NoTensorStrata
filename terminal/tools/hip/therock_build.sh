#!/bin/bash
# therock_build.sh - the engine against a TheRock tree (the newest ROCm on this card without touching the system ROCm),
# in its own build dir, then - on request - a serve from that binary through the owner's gates.
#
#   terminal/tools/hip/therock_build.sh [THEROCK_DIR] [BUILD_DIR] [--probe [PORT]]
#     THEROCK_DIR  an unpacked therock-dist-linux-gfx103X-all-<version> tree (flat: bin/ lib/llvm lib/cmake; default: the newest under
#                  NOTENSOR_THEROCK_BASE); BUILD_DIR default: terminal/qwen4_lite_therock
#     --probe      after the build: start a serve from THAT binary (NOTENSOR_QWEN4_ENGINE), run the gates, stop it
#
# Why: Windows runs TheRock 10.4.0a20261212; the same tree exists for Linux/gfx103X. Building the fork against it
# answers "does everything still work on ROCm 10" on this box - an error is then ours to fix in OUR source and
# recompile. The rocBLAS tuning table is per library version: after the build, `--target tune_rocblas` makes a new one
# (docs/WINDOWS.md §5); until then the serve logs "version mismatch" and runs rocBLAS's default kernels.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TERMINAL=$(cd "$HERE/../.." && pwd); ROOT=$(cd "$TERMINAL/.." && pwd)
THEROCK=${1:-}; BUILD=${2:-}; PROBE=0; PORT=23430; ARCHS=""
prev=""
for a in "$@"; do
  case "$prev" in --arch) ARCHS=$a; prev=""; continue;; esac
  case "$a" in --probe) PROBE=1;; --arch) prev=$a;; [0-9]*) PORT=$a;; esac
done
# the build follows the card in this PC, not a hardcoded gfx1030: STRATA_HIP_ARCHS / --arch (gfx1030;gfx1031;gfx1032
# makes one binary for every discrete RDNA2 sibling); empty leaves auto-detection + unsupported-GPU refusal to --check-build
[ -n "$ARCHS" ] || ARCHS=${STRATA_HIP_ARCHS:-}
ARCHS=${ARCHS//,/;}
if [ -z "$THEROCK" ] || [ "${THEROCK#-}" != "$THEROCK" ]; then
  BASE=${NOTENSOR_THEROCK_BASE:-}
  [ -n "$BASE" ] && THEROCK=$(ls -d "$BASE"/[0-9]*/ 2>/dev/null | sort -V | tail -1); THEROCK=${THEROCK%/}
fi
[ -n "$BUILD" ] || BUILD="$TERMINAL/qwen4_lite_therock"
[ -x "$THEROCK/lib/llvm/bin/clang++" ] || { echo "no TheRock tree at $THEROCK (need <tree>/lib/llvm/bin/clang++)" >&2; exit 2; }
CLANG="$THEROCK/lib/llvm/bin/clang++"
VER=$(basename "$THEROCK")
SEL=$(PYTHONPATH="$TERMINAL" python3 -m strata_control.therock --check-build --arch "$ARCHS" --repo-root "$ROOT" --root "$THEROCK") \
  || { echo "build refused by the GPU pre-flight (see the REFUSED lines above)" >&2; exit 2; }
ARCHS=${SEL// /;}
echo "therock: $THEROCK ($VER) | build: $BUILD | arch: $ARCHS"
PYTHONPATH="$TERMINAL" python3 -m strata_control.therock --root "$THEROCK" --arch "${ARCHS%%;*}" --repo-root "$ROOT" --audit >/dev/null || true
cd "$TERMINAL"
cmake -S ../engine -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$THEROCK/lib/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$CLANG" -DCMAKE_HIP_COMPILER="$CLANG" \
  -DROCM_HOME="$THEROCK" -DCMAKE_PREFIX_PATH="$THEROCK/lib/cmake" \
  -DCMAKE_HIP_ARCHITECTURES="$ARCHS" -DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_INKLING2=ON -DSTRATA_MMQ=ON -DSTRATA_MMQ_TAB=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_ORCA_Q4KS_MMQ=ON \
  -DSTRATA_BUILD_INKLING=ON
# 13.12.: inkling2's recursive JSON readers (std::vector<JVal> inside JVal itself) needed their special
# members moved out-of-line - GCC 16's hardened libstdc++ (the TheRock clang rides the system headers)
# rejected the incomplete-type pattern the old one deferred. The fix is in the four readers; the flags
# are back so the probe covers the full stack again.

cmake --build "$BUILD" --config Release --target strata tune_rocblas -j"$(nproc)"
echo "--- built: $("$BUILD/strata" --version 2>&1 | head -1) ---"
if [ "$PROBE" = 1 ]; then
  OUT="$ROOT/docs/dev-log/benches/therock-probe/$VER"; mkdir -p "$OUT"
  LOCK=${STRATA_GPU_LOCK:-$ROOT/.gpu-lock}   # the lock the box's other GPU probes use: STRATA_GPU_LOCK overrides
  [ -f "$LOCK" ] && { echo "GPU locked: $(cat "$LOCK")" >&2; exit 3; }
  echo "$(date +%H:%M) therock probe of $VER on $PORT" > "$LOCK"
  start_serve() {   # start_serve <log> [extra env...]: the launcher with the TheRock binary; env first
    local log=$1; shift
    ( cd "$TERMINAL" && env "$@" NOTENSOR_THEROCK_ROOT="$THEROCK" ROCM_HOME="$THEROCK" STRATA_ROCM_TRACE=1 STRATA_ROCBLAS_TUNING="$TERMINAL/tools/hip" NOTENSOR_QWEN4_ENGINE="$BUILD/strata" NOTENSOR_RELEASE_NOTICE=0 setsid nohup ./bin/notstrata q40 -p "$PORT" > "$log" 2>&1 & )
    for i in $(seq 1 200); do curl -s --max-time 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"id"' && return 0; sleep 3; done
    return 1
  }
  if ! start_serve "$OUT/serve.log"; then
    # classify the failure (docs/WINDOWS.md §5 / the ROCm-10 crash plan): userspace runtime vs kernel driver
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
