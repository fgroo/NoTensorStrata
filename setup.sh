#!/bin/sh
# NoTensorStrata setup and launch wrapper for Linux (our fork: Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini).
# Sets up terminal/.venv (Python 3.10+ runtime deps), checks ROCm / HIP runtime & build packages,
# builds missing fork engines via terminal/bin/notstrata (build-x3d, build-x3d-q4, build-vision),
# and configures Qwen4 defaults via `notstrata setup`. Pass `--upstream` (or STRATA_UPSTREAM_SETUP=1)
# to invoke the legacy upstream terminal/setup.py installer.
cd "$(dirname "$0")" || exit 1
REPO_ROOT=$PWD
# the Terminal's sources and everything setup writes live in terminal/ (0.2.16 layout); an older clone's .venv moves there once
if [ -f terminal/setup.py ]; then
  [ -e terminal/.venv ] || { [ -x .venv/bin/python ] && mv .venv terminal/.venv; }
  cd terminal || exit 1
fi
TERMINAL_DIR=$PWD
# A bundled Python runtime (the python/ folder of the terminal archive) is used when it is there: nothing to find,
# install or download. (./setup.sh --upstream ... calls upstream terminal/setup.py directly.)
if [ -x python/bin/python3 ]; then
  PYTHONNOUSERSITE=1; export PYTHONNOUSERSITE
  unset PYTHONHOME PYTHONPATH
  if [ "${STRATA_UPSTREAM_SETUP:-0}" = "1" ] || [ "${1:-}" = "--upstream" ]; then
    [ "${1:-}" = "--upstream" ] && shift
    exec python/bin/python3 setup.py "$@"
  fi
  STRATA_PYTHON="$TERMINAL_DIR/python/bin/python3"
  export STRATA_PYTHON
  case "${1:-}" in
    --check|check) shift; exec "$STRATA_PYTHON" -m strata_control.rocm_check --mode all --repo-root "$REPO_ROOT" "$@" ;;
  esac
  if [ -x "$TERMINAL_DIR/bin/notstrata" ]; then
    exec "$TERMINAL_DIR/bin/notstrata" "${@:-setup}"
  fi
  exec python/bin/python3 setup.py "$@"
fi
# Python 3.10+ that can make a venv WITH pip: Debian/Ubuntu ship `venv` without `ensurepip` (that is the separate
# python3-venv package), and a venv made without it has no pip
ok_py() { "$1" -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
# a .venv from an earlier run that failed half-way has a python but no pip: start it again
if [ -x .venv/bin/python ] && ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  # uv's own Python only on NixOS (its Python cannot load pip wheels' libraries), or when asked: STRATA_UV=1.
  # Everywhere else the standard venv stays the default (#662: a silent toolchain change was not wanted).
  UV=""
  if [ "${STRATA_UV:-}" = "1" ] || grep -qi '^ID=nixos' /etc/os-release 2>/dev/null; then
    UV="$(command -v uv 2>/dev/null || true)"
  fi
  PY=""
  if [ -n "$UV" ]; then
    # Prefer uv's own interpreter: unlike Nix's Python, it works naturally with pip wheels using dlopen.
    PY=3.12
  else
    for c in python3 python; do
      if command -v "$c" >/dev/null 2>&1 && ok_py "$c"; then
        PY=$c; break
      fi
    done
  fi
  # macOS: the system Python is 3.9; a standalone Python 3.12 goes into .python (no sudo, no Homebrew; pinned)
  if [ -z "$PY" ] && [ "$(uname -s)" = Darwin ]; then
    if [ ! -x .python/python/bin/python3 ]; then
      PBS="https://github.com/astral-sh/python-build-standalone/releases/download/20261009/cpython-3.12.15%2B20261009-aarch64-apple-darwin-install_only.tar.gz"
      echo "Python 3.10+ is needed; downloading a standalone Python 3.12 into .python (25 MB) ..."
      mkdir -p .python && curl -fL --retry 3 -o .python/python.tar.gz "$PBS" || { echo "could not download Python"; exit 1; }
      if [ "$(shasum -a 256 .python/python.tar.gz | cut -d" " -f1)" != "83dcb04777c798bd95f3687acf9ae84b09860272ee6bdfb05be8bcf9447f75b8" ]; then
        rm -f .python/python.tar.gz; echo "the Python download does not match its pinned SHA-256"; exit 1
      fi
      tar xzf .python/python.tar.gz -C .python && rm -f .python/python.tar.gz
    fi
    PY=.python/python/bin/python3
  fi
  if [ -z "$PY" ]; then
    echo "Python 3.10+ with venv is needed; installing it (sudo will ask for your password) ..."
    if command -v apt-get >/dev/null 2>&1; then
      sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip
    elif command -v dnf >/dev/null 2>&1; then
      sudo dnf install -y python3 python3-pip
    elif command -v pacman >/dev/null 2>&1; then
      sudo pacman -S --noconfirm python python-pip
    fi
    PY=python3
    if ! ok_py "$PY"; then
      echo "Please install Python 3.10 or newer with venv (Ubuntu/Debian: sudo apt install python3-venv), then run"
      echo "./setup.sh again. On NixOS, add uv to environment.systemPackages."
      exit 1
    fi
  fi
  if [ -n "$UV" ]; then
    # Force an uv-managed interpreter: pip wheels may dlopen libraries outside the Nix store.
    "$UV" venv --managed-python --seed --python "$PY" .venv || { echo "Could not create the uv environment in .venv."; exit 1; }
  else
    # a private environment inside this folder (system Python stays untouched; newer distros refuse global pip)
    "$PY" -m venv .venv || { rm -rf .venv; echo "could not create .venv: sudo apt install python3-venv"; exit 1; }
  fi
fi

VENV_PY="$TERMINAL_DIR/.venv/bin/python"
STRATA_PYTHON="$VENV_PY"
export STRATA_PYTHON
PATH="$TERMINAL_DIR/.venv/bin:$TERMINAL_DIR/bin:$PATH"
export PATH

ensure_runtime_pkgs() {
  if "$VENV_PY" -c "import jinja2, yaml, regex, psutil, requests, numpy, PIL" >/dev/null 2>&1; then
    return 0
  fi
  if [ -f "$TERMINAL_DIR/requirements.txt" ]; then
    echo "Installing Python runtime packages into terminal/.venv ..."
    "$VENV_PY" -m pip install --disable-pip-version-check -r "$TERMINAL_DIR/requirements.txt" || exit 1
  fi
}

print_help() {
  cat <<'EOF'
NoTensorStrata fork setup & launcher wrapper (terminal/bin/notstrata)

Usage:
  ./setup.sh                         Check ROCm/HIP + Python env, build missing engines (if confirmed), run Qwen4 setup
  ./setup.sh --check                 Check ROCm / HIP runtime, compiler, headers, CMake packages & tools (no build)
  ./setup.sh doctor                  Full diagnostic check (engines, ROCm/HIP packages, hugepages, pack, model)
  ./setup.sh build | build-q4 | build-vision | build-all
                                     Verify ROCm/HIP packages and compile fork binaries
  ./setup.sh setup [ARGS]            Run hardware/quant-aware Qwen4 setup (`notstrata setup`)
  ./setup.sh select <MODELS_DIR>     Remember the models directory (`notstrata select`)
  ./setup.sh q40|q38|ink|ink-fast... Forward serve/control command directly to `notstrata`
  ./setup.sh --yes [--build]         Unattended check/setup (add --build to compile missing binaries)
  ./setup.sh --upstream [ARGS]       Run upstream terminal/setup.py instead of the fork workflow
EOF
}

if [ "${STRATA_UPSTREAM_SETUP:-0}" = "1" ] || [ "${1:-}" = "--upstream" ]; then
  [ "${1:-}" = "--upstream" ] && shift
  exec "$VENV_PY" setup.py "$@"
fi

NOTSTRATA="$TERMINAL_DIR/bin/notstrata"

# the launcher on PATH (the owner, 06.12. 21:15): a wrapper with this repo's absolute path baked in, so
# `notstrata` works from anywhere; idempotent - re-running setup.sh reinstalls it
if [ -x "$NOTSTRATA" ]; then
  mkdir -p "$HOME/.local/bin"
  printf '#!/bin/sh\nexec "%s/terminal/bin/notstrata" "$@"\n' "$REPO_ROOT" > "$HOME/.local/bin/notstrata"
  chmod +x "$HOME/.local/bin/notstrata"
  case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) echo "  note: $HOME/.local/bin is not on your PATH - add it once:  export PATH=\"\$HOME/.local/bin:\$PATH\"";;
  esac
  echo "  installed: $HOME/.local/bin/notstrata -> this repo's launcher"
fi
[ -x "$NOTSTRATA" ] || { echo "setup.sh: missing $NOTSTRATA" >&2; exit 1; }

case "${1:-}" in
  -h|--help|help)
    print_help
    exit 0
    ;;
  --check|check)
    shift
    PYTHONPATH="$TERMINAL_DIR" "$VENV_PY" -m strata_control.rocm_check --mode all --repo-root "$REPO_ROOT" "$@"
    exit $?
    ;;
  --setup)
    shift
    ensure_runtime_pkgs
    PYTHONPATH="$TERMINAL_DIR" "$VENV_PY" -m strata_control.rocm_check --mode runtime --repo-root "$REPO_ROOT" --quiet-ok || true
    exec "$NOTSTRATA" setup "$@"
    ;;
  doctor|select|models|use|pack|stop|heal|ram|parallel|q38|q38fn|q40|q40-512k|q40-1m|q40mid|ink|ink-fast|build|build-q4|build-vision|build-all|setup)
    ensure_runtime_pkgs
    exec "$NOTSTRATA" "$@"
    ;;
esac

# Default fork setup flow: ./setup.sh [--yes] [--build] [--no-build] [--models DIR]
YES=0
DO_BUILD=auto
MODELS_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) YES=1; shift ;;
    --build) DO_BUILD=1; shift ;;
    --no-build) DO_BUILD=0; shift ;;
    --models)
      [ $# -ge 2 ] || { echo "setup.sh: --models requires a path" >&2; exit 2; }
      MODELS_ARG=$2; shift 2 ;;
    *)
      echo "setup.sh: unknown option '$1' (see ./setup.sh --help, or use --upstream for upstream setup.py)" >&2
      exit 2 ;;
  esac
done

ensure_runtime_pkgs

echo "== 1/3 Checking ROCm / HIP & build tools =="
ROCM_OK=1
if ! PYTHONPATH="$TERMINAL_DIR" "$VENV_PY" -m strata_control.rocm_check --mode all --repo-root "$REPO_ROOT"; then
  ROCM_OK=0
fi

echo ""
echo "== 2/3 Checking fork engine binaries =="
MISSING_BINS=""
[ -x "$TERMINAL_DIR/build-x3d/strata" ] && echo "  ✓ terminal/build-x3d/strata (Flash-Next / Inkling)" || { echo "  ✗ terminal/build-x3d/strata missing"; MISSING_BINS="$MISSING_BINS build"; }
[ -x "$TERMINAL_DIR/build-x3d-q4/strata" ] && echo "  ✓ terminal/build-x3d-q4/strata (Qwen4-35B-A3B)" || { echo "  ✗ terminal/build-x3d-q4/strata missing"; MISSING_BINS="$MISSING_BINS build-q4"; }
[ -x "$TERMINAL_DIR/build-vision/bin/strata-vision" ] && echo "  ✓ terminal/build-vision/bin/strata-vision (CPU vision offload)" || { echo "  ✗ terminal/build-vision/bin/strata-vision missing"; MISSING_BINS="$MISSING_BINS build-vision"; }

if [ -n "$MISSING_BINS" ]; then
  if [ "$DO_BUILD" = "0" ]; then
    echo "Skipping engine compilation (--no-build)."
  else
    WANT_BUILD=0
    if [ "$DO_BUILD" = "1" ] || [ "$YES" = "1" ]; then
      WANT_BUILD=1
    elif [ -t 0 ]; then
      printf "Build missing fork binary targets now (%s)? [Y/n] " "${MISSING_BINS# }"
      read -r ans
      case "${ans:-y}" in y|Y|yes|YES) WANT_BUILD=1 ;; esac
    fi
    if [ "$WANT_BUILD" = "1" ]; then
      [ "$ROCM_OK" = "1" ] || { echo "setup.sh: cannot compile because required ROCm / HIP packages are missing (see install command above)." >&2; exit 1; }
      for tgt in $MISSING_BINS; do
        "$NOTSTRATA" "$tgt" || exit 1
      done
    fi
  fi
elif [ "$ROCM_OK" = "0" ]; then
  echo "setup.sh: warning — some ROCm / HIP packages or runtime tools are missing (see above)." >&2
fi

echo ""
echo "== 3/3 Qwen4 setup & diagnostics =="
ROOT_HINT=${MODELS_ARG:-${MODELS_ROOT:-${NOTENSOR_MODELS:-}}}
if [ -z "$ROOT_HINT" ] && [ -f "$HOME/.notensor/models-dir" ]; then
  ROOT_HINT=$(cat "$HOME/.notensor/models-dir")
fi
if [ -n "$ROOT_HINT" ] && [ -d "$ROOT_HINT" ]; then
  SETUP_ARGS="--models $ROOT_HINT"
  if [ "$YES" = "1" ]; then
    "$NOTSTRATA" setup --models "$ROOT_HINT" --yes || true
  else
    "$NOTSTRATA" setup --models "$ROOT_HINT" || true
  fi
  "$NOTSTRATA" doctor || true
else
  echo "  Models directory is not configured yet."
  echo "  Next:"
  echo "    ./terminal/bin/notstrata select /path/to/models"
  echo "    ./setup.sh            # configures Qwen4 defaults + verifies doctor"
  echo "    ./terminal/bin/notstrata q40   # serve Qwen4-35B-A3B"
  echo "    ./terminal/bin/notstrata q38   # serve Qwen3.8-Flash-Next"
fi
