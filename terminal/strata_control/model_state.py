"""Isolated per-model setup state helpers (`~/.notensor/<model>-setup.json`)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from strata_control import atomic

SUPPORTED_MODELS = ("q40", "q38", "ink")

_ALIASES = {
    "q4": "q40",
    "q40": "q40",
    "q40mid": "q40",
    "q4_lite": "q40",
    "qwen4": "q40",
    "qwen4-35b-a3b": "q40",
    "q38": "q38",
    "q38fn": "q38",
    "qwen3.8": "q38",
    "qwen38": "q38",
    "flash-next": "q38",
    "qwen4exp": "q38",
    "ink": "ink",
    "ink-fast": "ink",
    "inkling": "ink",
    "inkling2": "ink",
    "inkling-2-mini": "ink",
}


def normalize_model(name: str) -> str:
    """Map launcher/model spelling onto canonical isolation key (`q40`, `q38`, `ink`).  The q40 presets carry their
    context as a token after the preset (q40-512k, q40_1M - the launcher's spelling, either case): the family is q40."""
    key = (name or "").strip().lower()
    key = re.sub(r"^q40[-_](256k|512k|1m|1024k|262144|524288|1048576)?$", "q40", key)   # the launcher's own spellings, nothing else
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"unknown model {name!r}; expected one of: q40, q38, ink")


def state_dir() -> Path:
    """Directory holding per-model setup files (respects `NOTENSOR_STATE_DIR`)."""
    override = os.environ.get("NOTENSOR_STATE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".notensor"


def prefs_path(model: str) -> Path:
    """Canonical per-model setup state file (`<state_dir>/<model>-setup.json`)."""
    norm = normalize_model(model)
    return state_dir() / f"{norm}-setup.json"


def legacy_q4_prefs_path() -> Path:
    """Legacy pre-Phase-2 Qwen4 preferences path (`<state_dir>/q4-setup.json`)."""
    return state_dir() / "q4-setup.json"


def load_model_prefs(model: str) -> dict[str, Any] | None:
    """Load `model`'s setup state strictly without cross-talk between models."""
    norm = normalize_model(model)
    candidates = [prefs_path(norm)]
    if norm == "q40":
        candidates.append(legacy_q4_prefs_path())
    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                return None
    return None


def save_model_prefs(model: str, payload: dict[str, Any], out_path: Path | None = None) -> Path:
    """Persist per-model setup state atomically into `<model>-setup.json`."""
    norm = normalize_model(model)
    dst = Path(out_path) if out_path is not None else prefs_path(norm)
    dst.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["model"] = norm
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    atomic.replace(tmp, dst)
    return dst
