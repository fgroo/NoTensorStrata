#!/usr/bin/env bash
# uninstall.sh - remove the NoTensorStrata install footprint from this machine.
#
# Safe by default: it removes the INSTALL artifacts - the launcher wrappers, the PATH line
# setup's --add-path added, the Python venv + bundled runtime, and the saved setup state -
# and NEVER the downloaded models, your machine keys, logs or runs.  The repo clone itself
# is left in place.  The destructive parts are explicit opt-ins (see --help).
#
# Idempotent: running it twice is fine; anything already gone is simply not reported.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TERMINAL_DIR="$REPO_ROOT/terminal"
NOTENSOR_DIR="$HOME/.notensor"

dry=0
purge_state=0
purge_models=0
yes=0
for arg in "$@"; do
  case "$arg" in
    --dry-run|-n)   dry=1 ;;
    --purge-state)  purge_state=1 ;;
    --purge-models) purge_models=1 ;;
    --yes|-y)       yes=1 ;;
    -h|--help)
      cat <<'EOF'
uninstall.sh - remove the NoTensorStrata install footprint from this machine.

Safe by default: removes the INSTALL artifacts - the launcher wrappers, the PATH line
setup's --add-path added, the Python venv + bundled runtime, and the saved setup state -
and NEVER the downloaded models, your machine keys, logs or runs.  The repo clone stays.

  ./uninstall.sh               remove the install artifacts (keeps models + data)
  ./uninstall.sh --dry-run     print what would be removed, remove nothing
  ./uninstall.sh --purge-state ALSO remove ~/.notensor entirely (keys, logs, runs)
  ./uninstall.sh --purge-models ALSO delete the fork's model subdir - only that subdir,
                               never the whole models root (other models live there);
                               confirms first unless --yes

Idempotent: running it twice is fine.
EOF
      exit 0 ;;
    *) echo "uninstall: unknown option '$arg' (try --help)" >&2; exit 2 ;;
  esac
done

act() {
  if [ "$dry" = 1 ]; then
    echo "would remove: $1"
  else
    rm -rf -- "$1"
    echo "removed: $1"
  fi
}

# 1. the launcher wrappers (setup.sh writes notstratadev; the setup CLI writes notstrata)
for w in "$HOME/.local/bin/notstrata" "$HOME/.local/bin/notstratadev"; do
  if [ -e "$w" ]; then act "$w"; fi
done

# 2. the PATH line --add-path appended: the marked comment and the export under it.
#    Surgical - only that marked block; the rest of the rc is untouched.
rc="$HOME/.profile"
case "${SHELL:-}" in
  *bash*) rc="$HOME/.bashrc" ;;
  *zsh*)  rc="$HOME/.zshrc"  ;;
esac
if [ -f "$rc" ] && grep -q "NoTensorStrata: the notstrata wrapper on PATH" "$rc"; then
  if [ "$dry" = 1 ]; then
    echo "would remove: the --add-path PATH line in $rc"
  else
    sed -i '/# NoTensorStrata: the notstrata wrapper on PATH/,+1d' "$rc"
    echo "removed: the --add-path PATH line in $rc"
  fi
fi

# 3. the Python runtime setup built (reproducible - setup.sh rebuilds it)
for d in "$TERMINAL_DIR/.venv" "$TERMINAL_DIR/python" "$REPO_ROOT/.python" "$TERMINAL_DIR/.python"; do
  if [ -d "$d" ]; then act "$d"; fi
done

# 4. the saved setup state (the per-model answers + their backups)
for f in "$NOTENSOR_DIR"/*setup.json*; do
  if [ -e "$f" ]; then act "$f"; fi
done

# opt-in: the downloaded model files - ONLY the fork's model subdir (the `model` pointer),
# never the whole models root (other models live there).  Confirms before deleting.
if [ "$purge_models" = 1 ]; then
  model_path="$(cat "$NOTENSOR_DIR/model" 2>/dev/null || true)"
  if [ -n "$model_path" ] && [ -d "$model_path" ]; then
    if [ "$dry" = 1 ]; then
      echo "would remove: $model_path (the fork's model subdir)"
    else
      deleted=0
      if [ "$yes" = 1 ]; then
        rm -rf -- "$model_path"; echo "removed: $model_path (the fork's model subdir)"; deleted=1
      else
        echo "about to delete the fork's model subdir: $model_path"
        read -r -p "delete it? [y/N] " ans || ans=""
        case "$ans" in [yY]|[yY][eE][sS]) rm -rf -- "$model_path"; echo "removed: $model_path (the fork's model subdir)"; deleted=1 ;; *) echo "kept: $model_path" ;; esac
      fi
      if [ "$deleted" = 1 ] && [ -e "$NOTENSOR_DIR/model" ]; then rm -f -- "$NOTENSOR_DIR/model"; echo "removed: the model pointer"; fi
    fi
  else
    echo "no model recorded - nothing to purge"
  fi
fi

# opt-in: the whole state dir (machine keys, logs, runs) - not the default
if [ "$purge_state" = 1 ] && [ -d "$NOTENSOR_DIR" ]; then act "$NOTENSOR_DIR"; fi

if [ "$dry" = 1 ]; then
  echo "dry run: nothing was removed."
else
  echo "done. Your downloaded models and data were kept."
fi