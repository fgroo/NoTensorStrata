#!/bin/bash
# run-notstratadev-tuned.sh - q40-1m with the 64-row extended rocBLAS table (tools/tensile/*-q4lite-ext.txt, with a
# copy beside the shipped tables in terminal/tools/hip/) through the DEV launcher.
#
# NOT ADOPTED (21.12.2026; record: longctx-probe/qwen4-context/ab-rocblas-tuned-20261221/README.md): +2-7 % prefill on
# prompts under ~900 tokens, inside the 7-9 % boot-to-boot noise; nothing on long prompts (their rows are the shipped
# ones); the greedy output changes (other kernels: not bit-identical, no L0 gate run).  STRATA_MMQ_DIRECT and
# STRATA_DENSE_MMQ are not in this config: the first is live on this HIP build (39/40 layers) but left decode unchanged
# and the output different; the second measured slower.
#
# Mechanics: never terminal/bin/notstrata bare - it reads ~/.notensor.  The launcher reads
# $NOTENSOR_STATE_DIR/q40-setup.json and puts that file's env block ON TOP of the environment (serve/server.py,
# child_env), so an exported STRATA_ROCBLAS_TUNING around it is overridden: the tuned setup is materialised as
# q40-setup.json in its own state dir and the launcher is pointed there.  It does not touch the posture's setup file.
#   Usage: STRATA_MODELS_ROOT=/path/to/models tools/qwen4/run-notstratadev-tuned.sh [notstrata args]      default preset: q40-1m
set -euo pipefail
if [ -z "${STRATA_MODELS_ROOT:-}" ]; then
  echo "usage: STRATA_MODELS_ROOT=/path/to/models tools/qwen4/run-notstratadev-tuned.sh [notstrata args]" >&2
  exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
TERMINAL="$REPO_ROOT/terminal"                      # tools/qwen4 -> this tree's terminal (a worktree's or the main tree's)
TABLE="$TERMINAL/tools/hip/gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-q4lite-ext.txt"
[ -f "$TABLE" ] || { echo "no tuning table: $TABLE (run from a tree that carries it)" >&2; exit 2; }
LAUNCHER=${NOTENSORSTRATA_DEV_LAUNCHER:-$HOME/.local/bin/notstratadev}
[ -x "$LAUNCHER" ] || { echo "no dev launcher: $LAUNCHER" >&2; exit 2; }
STATE=${Q40_TUNED_STATE:-$HOME/.notensor-dev/tuned-rocblas}
mkdir -p "$STATE"
python3 - "$HERE/q40-setup-tuned.json" "$STATE/q40-setup.json" "$TABLE" "$STRATA_MODELS_ROOT" "$REPO_ROOT" <<'PY'
import json, sys

models_root = sys.argv[4].rstrip("/")
repo_root = sys.argv[5].rstrip("/")

def expand(obj):
    if isinstance(obj, str):
        return obj.replace("<MODELS_ROOT>", models_root).replace("<REPO_ROOT>", repo_root)
    if isinstance(obj, list):
        return [expand(x) for x in obj]
    if isinstance(obj, dict):
        return {k: expand(v) for k, v in obj.items()}
    return obj

c = expand(json.load(open(sys.argv[1], encoding="utf-8")))
env = c.setdefault("env", {})
env.pop("STRATA_ROCBLAS_TUNING", None)
env["STRATA_GEMM_ROCBLAS_TUNING"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w", encoding="utf-8"), indent=2)
PY
export NOTENSOR_STATE_DIR="$STATE"
[ $# -gt 0 ] || set -- q40-1m
exec "$LAUNCHER" "$@"
