#!/bin/sh
# NoTensorStrata setup and launch wrapper for Linux (our fork: Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini).
# Sets up terminal/.venv (Python 3.10+ runtime deps), checks ROCm / HIP runtime & build packages,
# builds missing fork engines via terminal/bin/notstrata (qwen38-flash-next, qwen4_lite, build-vision),
# and configures Qwen4 defaults via `notstrata setup`. Pass `--upstream` (or STRATA_UPSTREAM_SETUP=1)
# to invoke the legacy upstream terminal/setup.py installer.
cd "$(dirname "$0")" || exit 1
REPO_ROOT=$PWD
# Dev vs release marker (matches terminal/bin/notstrata and strata_control/setup_cli.py):
# a dev checkout carries docs/dev-log/ and isolates state in ~/.notensor-dev via `notstratadev`;
# a release cut omits docs/dev-log/ and uses ~/.notensor via `notstrata`.
IS_DEV_TREE=0
[ -d "$REPO_ROOT/docs/dev-log" ] && IS_DEV_TREE=1

# the launcher on PATH - one definition, two callers (the bundled-runtime shortcut execs away, so its
# shim install happens here, before it; the venv flow calls it again below - idempotent)
install_shim() {
  NOTSTRATA="$TERMINAL_DIR/bin/notstrata"
  [ -x "$NOTSTRATA" ] || return 0
  mkdir -p "$HOME/.local/bin"
  if [ "$IS_DEV_TREE" = "1" ]; then
    SHIM_NAME=notstratadev
    printf '#!/bin/sh\nNOTENSOR_STATE_DIR="${NOTENSOR_STATE_DIR:-$HOME/.notensor-dev}"\nexport NOTENSOR_STATE_DIR\nexec "%s/terminal/bin/notstrata" "$@"\n' "$REPO_ROOT" > "$HOME/.local/bin/$SHIM_NAME"
  else
    SHIM_NAME=notstrata
    printf '#!/bin/sh\nexec "%s/terminal/bin/notstrata" "$@"\n' "$REPO_ROOT" > "$HOME/.local/bin/$SHIM_NAME"
  fi
  chmod +x "$HOME/.local/bin/$SHIM_NAME"
  echo "  installed: $HOME/.local/bin/$SHIM_NAME -> this repo's launcher"
  case ":$PATH:" in
    *":$HOME/.local/bin:"*) return 0 ;;
  esac
  force_path=0
  no_path=0
  read_only=0
  case "$*" in *"--add-path"*) force_path=1 ;; esac
  case "$*" in *"--no-path"*) no_path=1 ;; esac
  case "${1:-}" in --check|check|--plan|plan|-h|--help) read_only=1 ;; esac
  if [ "$force_path" = "1" ] || { [ "$no_path" = "0" ] && [ "$read_only" = "0" ]; }; then
    case "${SHELL:-}" in
      *zsh*) rc_file="$HOME/.zshrc" ;;
      *bash*) rc_file="$HOME/.bashrc" ;;
      *) rc_file="$HOME/.profile" ;;
    esac
    if { [ -f "$rc_file" ] && grep -q ".local/bin" "$rc_file"; }; then
      PATH="$HOME/.local/bin:$PATH"; export PATH
      return 0
    fi
    if printf '\n# NoTensorStrata: the %s wrapper on PATH (added by setup)\nexport PATH="$HOME/.local/bin:$PATH"\n' "$SHIM_NAME" >> "$rc_file"; then
      echo "  added ~/.local/bin to PATH in $rc_file - open a new shell, or: source $rc_file"
    else
      echo "  note: could not write $rc_file - add it by hand:  export PATH=\"\$HOME/.local/bin:\$PATH\""
    fi
    PATH="$HOME/.local/bin:$PATH"; export PATH
    return 0
  fi
  echo "  note: $HOME/.local/bin is not on your PATH - re-run with --add-path (or by hand:  export PATH=\"\$HOME/.local/bin:\$PATH\")"
}

# Dev/release state split: only a dev checkout (docs/dev-log/) defaults to ~/.notensor-dev;
# release installs keep the default ~/.notensor (overridable via NOTENSOR_STATE_DIR).
if [ "$IS_DEV_TREE" = "1" ]; then
  export NOTENSOR_STATE_DIR="${NOTENSOR_STATE_DIR:-$HOME/.notensor-dev}"
fi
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
    # The bundled-runtime shortcut.  A flag-style invocation is a setup word (the owner's 10.12. example:
    # "./setup.sh --interactive --offline --path DIR") - the setup CLI owns those, so they route as
    # `notstrata setup <flags>`; the launcher's serve flags after a mode word (./setup.sh q40 ...) stay
    # untouched, and a bare ./setup.sh is still `notstrata setup`.
    install_shim "$@"
    case "${1:-}" in
      "") exec "$TERMINAL_DIR/bin/notstrata" setup ;;
      -*) exec "$TERMINAL_DIR/bin/notstrata" setup "$@" ;;
    esac
    exec "$TERMINAL_DIR/bin/notstrata" "$@"
  fi
  exec python/bin/python3 setup.py "$@"
fi
# Python 3.10+ that can make a venv WITH pip: Debian/Ubuntu ship `venv` without `ensurepip` (that is the separate
# python3-venv package), and a venv made without it has no pip
ok_py() { "$1" -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
# The venv is built ONLY by the paths that run strata code: a check or a help must not leave a
# hollow .venv behind (09.12. wound: ./setup.sh --check created terminal/.venv and exited before
# the packages went in, so every later command warned "cannot import the serve's packages").
ensure_runtime() {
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
}

# A python for the stdlib-only checks (rocm_check): an existing venv or a system Python 3.10+ -
# nothing is built for a check, so --check never leaves a hollow .venv behind.
check_py() {
  if [ -x "$TERMINAL_DIR/.venv/bin/python" ]; then echo "$TERMINAL_DIR/.venv/bin/python"; return 0; fi
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && ok_py "$c"; then echo "$c"; return 0; fi
  done
  return 1
}

ensure_runtime_pkgs() {
  ensure_runtime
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
  ./setup.sh --path DIR              Setup with the models folder said up front (--path == --models; wins over everything)
  ./setup.sh -i --offline            Interactive wizard, verify-only (the folder dialog opens when no --path is given)
  ./setup.sh --check                 Check ROCm / HIP runtime, compiler, headers, CMake packages & tools (no build)
  ./setup.sh doctor                  Full diagnostic check (engines, ROCm/HIP packages, hugepages, pack, model)
  ./setup.sh build | build-q4 | build-vision | build-glimmer | build-nemochonk | build-all
                                     Verify ROCm/HIP packages and compile fork binaries
  ./setup.sh tune | migrate          Adaptive flag autotuner / backup-safe config migration
  ./setup.sh setup [ARGS]            Run hardware/quant-aware Qwen4 setup (`notstrata setup`)
  ./setup.sh select <MODELS_DIR>     Remember the models directory (`notstrata select`)
  ./setup.sh q40|q38|ink|ink-fast|glimmer15|nemochonk...
                                     Forward serve/control command directly to `notstrata`
  ./setup.sh --tune-ram | --paging   Audit and apply Linux AMDGPU/VM/THP paging tuning via sudo
  ./setup.sh --yes [--build]         Unattended check/setup (add --build to compile missing binaries)
  ./setup.sh --update                Get the newest code, then run the setup flow (a running serve updates via update-serve.sh)
  ./setup.sh --upstream [ARGS]       Run upstream terminal/setup.py instead of the fork workflow
EOF
}

if [ "${STRATA_UPSTREAM_SETUP:-0}" = "1" ] || [ "${1:-}" = "--upstream" ]; then
  [ "${1:-}" = "--upstream" ] && shift
  ensure_runtime
  exec "$VENV_PY" setup.py "$@"
fi

NOTSTRATA="$TERMINAL_DIR/bin/notstrata"

# the launcher on PATH: a wrapper with this repo's absolute path baked in.
# On a dev tree (docs/dev-log/), installs `notstratadev` pointed at ~/.notensor-dev (leaving `notstrata`
# untouched); on a release tree, installs `notstrata` using the default ~/.notensor. Idempotent.
install_shim "$@"
[ -x "$NOTSTRATA" ] || { echo "setup.sh: missing $NOTSTRATA" >&2; exit 1; }

case "${1:-}" in
  -h|--help|help)
    print_help
    exit 0
    ;;
  --check|check)
    shift
    CPY=$(check_py) || { echo "setup.sh: Python 3.10+ with venv is needed - run ./setup.sh (it installs it)" >&2; exit 1; }
    PYTHONPATH="$TERMINAL_DIR" "$CPY" -m strata_control.rocm_check --mode all --repo-root "$REPO_ROOT" "$@"
    exit $?
    ;;
  --update)
    shift
    # The fork's update path (docs/UPDATE.md): a RUNNING serve updates live through update-serve.sh
    # (the port never goes dark) - never pull code under it here.  A stopped tree updates by code,
    # then the setup flow below finishes (engines + config).
    if pgrep -f "serve.server --engine strata" >/dev/null 2>&1; then
      echo "setup.sh: the serve is running - update it live instead:"
      echo "  ./update-serve.sh --mode q40 --port 23420 --ref origin/main   (docs/UPDATE.md)"
      exit 0
    fi
    echo "== getting the newest code =="
    UP=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null) || UP=""
    if [ -n "$UP" ]; then
      git -C "$REPO_ROOT" fetch origin 2>/dev/null || true
      git -C "$REPO_ROOT" log --oneline "HEAD..$UP" | head -10
      git -C "$REPO_ROOT" pull --ff-only || { echo "setup.sh: the pull did not fast-forward - resolve by hand (docs/UPDATE.md)" >&2; exit 1; }
    else
      echo "setup.sh: this branch tracks no remote - update by hand (docs/UPDATE.md)"
    fi
    ;;
  --setup)
    shift
    ensure_runtime_pkgs
    PYTHONPATH="$TERMINAL_DIR" "$VENV_PY" -m strata_control.rocm_check --mode runtime --repo-root "$REPO_ROOT" --quiet-ok || true
    exec "$NOTSTRATA" setup "$@"
    ;;
  doctor|select|models|use|pack|stop|heal|ram|parallel|tune|migrate|q38|q38fn|q40|q40[-_]*|q40mid|ink|ink-fast|glimmer15|glimmer15[-_]*|nemochonk|nemochonk[-_]*|build|build-q4|build-vision|build-glimmer|build-nemochonk|build-all|setup)
    ensure_runtime_pkgs
    exec "$NOTSTRATA" "$@"
    ;;
esac

# Default fork setup flow: ./setup.sh [--yes] [--build] [--no-build] [--models DIR | --path DIR] [-i] [--offline]
# (the owner, 10.12.: "./setup.sh --interactive --offline --path <the models folder>" must work; --path is the
# spoken spelling of --models and overrides everything - a flag never dialogues).  Unknown options still die
# loudly here; the setup flags below are forwarded to `notstrata setup` (setup_cli.py owns their parsing).
YES=0
DO_BUILD=auto
TUNE_RAM=0
HAS_FAMILY=0
MODELS_ARG=""
SETUP_ARGS=""
append_setup_arg() {  # POSIX sh-safe single-quote escaping so spaces/metachars in paths never split
  _sq=$(printf '%s' "$1" | sed "s/'/'\\\\''/g")
  SETUP_ARGS="$SETUP_ARGS '$_sq'"
}
setup_arg_value() {  # a flag that carries a value: both words go to SETUP_ARGS safely quoted
  [ $# -ge 2 ] || { echo "setup.sh: $1 requires a value" >&2; exit 2; }
  append_setup_arg "$1"
  append_setup_arg "$2"
}
while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) YES=1; shift ;;
    --tune-ram|--paging) TUNE_RAM=1; shift ;;
    --build) DO_BUILD=1; shift ;;
    --no-build) DO_BUILD=0; shift ;;
    --models|--path)
      [ $# -ge 2 ] || { echo "setup.sh: $1 requires a path" >&2; exit 2; }
      MODELS_ARG=$2; shift 2 ;;
    -i|--interactive|--offline|--plan|--json|--force-artifacts|--add-path|--no-path|--pull)
      append_setup_arg "$1"; shift ;;
    --family)
      HAS_FAMILY=1; setup_arg_value "$@"; shift 2 ;;
    --quant|--engram|--drafter|--vision|--kv|--ctx|--reserve-mib|--kv-resident|--save|--local-dir|--base-url)
      setup_arg_value "$@"; shift 2 ;;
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
if [ -x "$TERMINAL_DIR/qwen38-flash-next/strata-qwen38fn" ]; then echo "  ✓ terminal/qwen38-flash-next/strata-qwen38fn (Flash-Next / Inkling)"; elif [ -x "$TERMINAL_DIR/qwen38-flash-next/strata" ]; then echo "  ✓ terminal/qwen38-flash-next/strata (Flash-Next / Inkling, compat)"; else echo "  ✗ terminal/qwen38-flash-next/strata-qwen38fn missing"; MISSING_BINS="$MISSING_BINS build"; fi
if [ -x "$TERMINAL_DIR/qwen4_lite/strata-qwen4" ]; then echo "  ✓ terminal/qwen4_lite/strata-qwen4 (Qwen4-35B-A3B)"; elif [ -x "$TERMINAL_DIR/qwen4_lite/strata" ]; then echo "  ✓ terminal/qwen4_lite/strata (Qwen4-35B-A3B, compat)"; else echo "  ✗ terminal/qwen4_lite/strata-qwen4 missing"; MISSING_BINS="$MISSING_BINS build-q4"; fi
[ -x "$TERMINAL_DIR/build-vision/bin/strata-vision" ] && echo "  ✓ terminal/build-vision/bin/strata-vision (CPU vision offload)" || { echo "  ✗ terminal/build-vision/bin/strata-vision missing"; MISSING_BINS="$MISSING_BINS build-vision"; }
echo "  Optional fork binaries (informational):"
if [ -x "$TERMINAL_DIR/glimmer/strata-glimmer15" ]; then echo "    ✓ terminal/glimmer/strata-glimmer15 (Muse Glimmer 1.5)"; elif [ -x "$TERMINAL_DIR/glimmer/strata-glimmer" ]; then echo "    ✓ terminal/glimmer/strata-glimmer (Muse Glimmer 1.5, compat)"; else echo "    · terminal/glimmer/strata-glimmer15 not built (optional: ./setup.sh build-glimmer)"; fi
[ -x "$TERMINAL_DIR/nemochonk/strata-nemochonk" ] && echo "    ✓ terminal/nemochonk/strata-nemochonk (NemoChonk 95B-A7B)" || echo "    · terminal/nemochonk/strata-nemochonk not built (optional: ./setup.sh build-nemochonk)"
[ -x "$TERMINAL_DIR/build-vision-hip/bin/strata-vision-hip" ] && echo "    ✓ terminal/build-vision-hip/bin/strata-vision-hip (HIP vision offload)" || echo "    · terminal/build-vision-hip/bin/strata-vision-hip not built (optional)" 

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
echo "== 3/3 Hardware-adaptive all-model setup, paging audit & diagnostics =="
ROOT_HINT=${MODELS_ARG:-${MODELS_ROOT:-${NOTENSOR_MODELS:-}}}
MODELS_DIR_FILE="${NOTENSOR_STATE_DIR:-$HOME/.notensor}/models-dir"
if [ -z "$ROOT_HINT" ] && [ -f "$MODELS_DIR_FILE" ]; then
  ROOT_HINT=$(cat "$MODELS_DIR_FILE")
fi
FAM_EXTRA=""
if [ "$HAS_FAMILY" = "0" ]; then
  FAM_EXTRA="--family all"
fi
if [ -n "$ROOT_HINT" ] && [ -d "$ROOT_HINT" ]; then
  if [ "$YES" = "1" ]; then
    eval "set -- setup $FAM_EXTRA --models \"\$ROOT_HINT\" --yes $SETUP_ARGS"
  else
    eval "set -- setup $FAM_EXTRA --models \"\$ROOT_HINT\" $SETUP_ARGS"
  fi
  "$NOTSTRATA" "$@" || true
  "$NOTSTRATA" doctor || true
else
  # no configured folder: hand the question to the setup itself - the interactive wizard opens the folder
  # dialog (folder_dialog.py), a plain run falls back to its defaults.  The old advice block told the person
  # to run two more commands; the scan-first setup asks by itself (the owner, 10.12.).
  echo "  Models directory is not configured yet - the setup will ask (a folder with shards is adopted from)."
  eval "set -- setup $FAM_EXTRA $SETUP_ARGS"
  "$NOTSTRATA" "$@" || true
  "$NOTSTRATA" doctor || true
fi

# Linux AMDGPU/TTM, VM & THP paging tuning (equivalent to Windows enable-large-pages.ps1)
if [ "$(uname -s 2>/dev/null || echo unknown)" = "Linux" ]; then
  if PYTHONPATH="$TERMINAL_DIR" "$VENV_PY" -c "from strata_control import host_tune; raise SystemExit(0 if host_tune.has_amd_gpu() else 1)" 2>/dev/null; then
    HT_WARN=$(PYTHONPATH="$TERMINAL_DIR" "$VENV_PY" -c "from strata_control import host_tune; lines, nxt = host_tune.audit_host(); print('\\n'.join(lines)); raise SystemExit(0 if nxt else 2)" 2>/dev/null)
    HT_RC=$?
    if [ "$HT_RC" -eq 0 ]; then
      echo ""
      echo "== Linux AMDGPU/VM/THP Paging Audit =="
      printf '%s
' "$HT_WARN"
      WANT_TUNE=0
      if [ "$TUNE_RAM" = "1" ]; then
        WANT_TUNE=1
      elif [ "$YES" != "1" ] && [ -t 0 ]; then
        printf "Apply Linux AMDGPU/VM/THP paging tuning via sudo now? [Y/n] "
        read -r ans_ram
        case "${ans_ram:-y}" in y|Y|yes|YES) WANT_TUNE=1 ;; esac
      fi
      if [ "$WANT_TUNE" = "1" ]; then
        sudo "$NOTSTRATA" ram tune --apply || echo "  [warn] sudo notstrata ram tune --apply failed; re-run manually when ready."
      else
        echo "  [tip] Run: sudo ./setup.sh ram tune --apply   (or: ./setup.sh --tune-ram)"
      fi
    fi
  fi
fi
