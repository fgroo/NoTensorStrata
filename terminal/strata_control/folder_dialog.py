"""Native folder selection (the owner, 09.12.: "we might need a path parameter and a interactive like
opening file explorer or dolphin to select the target folder with all model shards") with a typed fallback
that never requires a desktop: on a TTY with a display, the folder dialog (zenity, then kdialog); otherwise
the typed path - the same thing setup asks today, so a script and a TTY session behave the same."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

#: How long a folder dialog may wait for the person (a hung display must not freeze the setup forever)
DIALOG_TIMEOUT_S = 300


def _dialog_dir(title: str, start: Path | None) -> str | None:
    """The folder a native dialog returns, or None.  zenity (GNOME) first, then kdialog (KDE - the reference
    box's desktop); both need a display, so on a TTY neither is offered and the caller's typed path takes over."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None
    zenity = shutil.which("zenity")
    if zenity:
        args = [zenity, "--file-selection", "--directory", f"--title={title}"]
        if start is not None and start.is_dir():
            args.append(f"--filename={start}{os.sep}")
        try:
            out = subprocess.run(args, capture_output=True, text=True, timeout=DIALOG_TIMEOUT_S)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    kdialog = shutil.which("kdialog")
    if kdialog:
        args = [kdialog, "--getexistingdirectory"]
        if start is not None and start.is_dir():
            args.append(str(start))
        try:
            out = subprocess.run(args, capture_output=True, text=True, timeout=DIALOG_TIMEOUT_S)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


def pick_folder(prompt: str, default: Path | None = None, *, input_fn: Callable[[str], str] = input) -> Path | None:
    """Where the model files live (or should live): a native folder dialog when a person is at a desktop, else a
    typed path.  None only when there is nothing to answer with (no dialog and EOF on the prompt) - the caller
    keeps its default then."""
    if sys.stdin.isatty():
        picked = _dialog_dir(prompt, default)
        if picked:
            return Path(picked)
    hint = f" [{default}]" if default else ""
    try:
        raw = input_fn(f"{prompt}{hint}: ").strip()
    except (EOFError, OSError):
        return None
    if not raw:
        return default
    return Path(raw).expanduser()