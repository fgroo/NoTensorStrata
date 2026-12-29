"""Zero-dependency live update status store and pure-ASCII banner renderer.

Stores atomic JSON status at ``${STATE_DIR}/update-status.json`` so
``update-serve.sh``, ``serve.server`` (``/health``, ``/metrics``, and
streaming notice banners), and operators share one live progress view.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

STATUS_FILENAME = "update-status.json"
DEFAULT_TERMINAL_TTL_S = 120.0

PIPELINE_STEPS: tuple[tuple[str, str], ...] = (
    ("PULLING", "PULL"),
    ("CONFIG", "CFG"),
    ("THEROCK", "THEROCK"),
    ("BUILDING", "BUILD"),
    ("TUNING", "TUNE"),
    ("WARMING_UP", "WARMUP"),
    ("READY", "READY"),
)
STATES: tuple[str, ...] = tuple(s for s, _ in PIPELINE_STEPS) + ("FAILED",)
STAGE_INDEX: dict[str, int] = {s: idx for idx, (s, _) in enumerate(PIPELINE_STEPS, start=1)}
TOTAL_STAGES = len(PIPELINE_STEPS)
DEFAULT_PROGRESS: dict[str, int] = {
    "PULLING": 10,
    "CONFIG": 20,
    "THEROCK": 40,
    "BUILDING": 65,
    "TUNING": 80,
    "WARMING_UP": 90,
    "READY": 100,
}


def default_state_dir() -> Path:
    env = os.environ.get("NOTENSOR_STATE_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".notensor"


def status_path(state_dir: str | Path) -> Path:
    return Path(state_dir) / STATUS_FILENAME


def _is_pid_alive(pid: Any) -> bool:
    if pid is None:
        return True
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return True
    if pid_int <= 0:
        return True
    if os.name == "nt":  # pragma: no cover - POSIX host
        return True
    try:
        os.kill(pid_int, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    payload = json.dumps(dict(data), indent=2, sort_keys=False) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)
    return path


def _normalize_skipped(raw: Sequence[str] | str | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [part.strip().upper() for part in raw.split(",")]
    else:
        items = [str(part).strip().upper() for part in raw]
    seen: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen


def _ascii_clean(value: Any) -> str:
    text = str(value if value is not None else "")
    text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    return text.encode("ascii", errors="replace").decode("ascii")


def _truncate(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 3] + "..."


def _format_elapsed(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs:02d}h{mins:02d}m{rem:02d}s"
    if mins:
        return f"{mins:02d}m{rem:02d}s"
    return f"{rem}s"


def read_status(state_dir: str | Path) -> dict[str, Any] | None:
    """Read raw status JSON without staleness filtering."""
    path = status_path(state_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def read_live_status(
    state_dir: str | Path,
    *,
    now: float | None = None,
    terminal_ttl_s: float = DEFAULT_TERMINAL_TTL_S,
) -> dict[str, Any] | None:
    """Return status when active (with alive PID) or freshly terminal within TTL."""
    data = read_status(state_dir)
    if not data:
        return None
    ts_now = time.time() if now is None else float(now)
    state = str(data.get("state") or "").upper()
    active = bool(data.get("active"))
    if active:
        if not _is_pid_alive(data.get("pid")):
            return None
        return data
    if state in ("READY", "FAILED"):
        try:
            updated_at = float(data.get("updated_at") or 0.0)
        except (TypeError, ValueError):
            return None
        if updated_at > 0.0 and (ts_now - updated_at) <= max(0.0, float(terminal_ttl_s)):
            return data
    return None


def write_status(
    state_dir: str | Path,
    *,
    state: str,
    detail: str = "",
    subproject: str = "",
    progress_pct: int | None = None,
    mode: str = "",
    port: int | None = None,
    old_sha: str = "",
    new_sha: str = "",
    patch_notes: str = "",
    pid: int | None = None,
    skipped_stages: Sequence[str] | str | None = None,
    error: str = "",
    active: bool | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Write or update ``update-status.json`` atomically."""
    norm_state = str(state).strip().upper()
    if norm_state not in STATES:
        raise ValueError(f"unknown update state {state!r}; expected one of {', '.join(STATES)}")
    ts = time.time() if now is None else float(now)
    prev = read_status(state_dir) or {}
    is_terminal = norm_state in ("READY", "FAILED")
    eff_active = (not is_terminal) if active is None else bool(active)

    prev_active = bool(prev.get("active"))
    if prev_active and prev.get("started_at"):
        started_at = float(prev["started_at"])
    elif not eff_active and prev.get("started_at"):
        started_at = float(prev["started_at"])
    else:
        started_at = ts

    if norm_state == "FAILED":
        stage_idx = int(prev.get("stage_idx") or 1)
    else:
        stage_idx = STAGE_INDEX[norm_state]

    if progress_pct is None:
        if norm_state == "FAILED":
            eff_pct = int(prev.get("progress_pct") or 0)
        else:
            eff_pct = DEFAULT_PROGRESS[norm_state]
    else:
        eff_pct = max(0, min(100, int(progress_pct)))

    if skipped_stages is None:
        eff_skipped = _normalize_skipped(prev.get("skipped_stages"))
    else:
        eff_skipped = _normalize_skipped(skipped_stages)

    eff_pid = pid if pid is not None else (prev.get("pid") if prev_active else os.getpid())
    record: dict[str, Any] = {
        "active": eff_active,
        "state": norm_state,
        "stage_idx": stage_idx,
        "total_stages": TOTAL_STAGES,
        "detail": _ascii_clean(detail),
        "subproject": _ascii_clean(subproject),
        "progress_pct": eff_pct,
        "started_at": started_at,
        "updated_at": ts,
        "pid": int(eff_pid) if eff_pid is not None else None,
        "mode": _ascii_clean(mode or prev.get("mode") or ""),
        "port": int(port) if port is not None else prev.get("port"),
        "old_sha": _ascii_clean(old_sha or prev.get("old_sha") or ""),
        "new_sha": _ascii_clean(new_sha or prev.get("new_sha") or ""),
        "patch_notes": _ascii_clean(patch_notes or prev.get("patch_notes") or ""),
        "error": _ascii_clean(error if (error or norm_state == "FAILED") else ""),
        "skipped_stages": eff_skipped,
    }
    _atomic_write_json(status_path(state_dir), record)
    return record


def clear_status(state_dir: str | Path) -> bool:
    """Remove ``update-status.json`` if present."""
    path = status_path(state_dir)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _step_tokens(status: Mapping[str, Any]) -> list[str]:
    state = str(status.get("state") or "").upper()
    failed = state == "FAILED"
    try:
        cur_idx = int(status.get("stage_idx") or (TOTAL_STAGES if state == "READY" else 1))
    except (TypeError, ValueError):
        cur_idx = 1
    skipped = set(_normalize_skipped(status.get("skipped_stages")))
    tokens: list[str] = []
    for idx, (st_name, label) in enumerate(PIPELINE_STEPS, start=1):
        is_skipped = (st_name in skipped) or (label in skipped)
        if failed and idx == cur_idx:
            tokens.append(f"[XX]{label}")
        elif state == "READY":
            tokens.append(f"[--]{label}" if is_skipped else f"[ok]{label}")
        elif idx < cur_idx:
            tokens.append(f"[--]{label}" if is_skipped else f"[ok]{label}")
        elif idx == cur_idx:
            tokens.append(f">>[{label}]<<")
        else:
            tokens.append(f"[--]{label}" if is_skipped else f"[..]{label}")
    return tokens


def render_ascii_banner(
    status: Mapping[str, Any],
    *,
    width: int = 74,
    now: float | None = None,
) -> str:
    """Render a compact pure-ASCII update status banner safe for framed boxes."""
    w = max(36, int(width))
    state = _ascii_clean(str(status.get("state") or "PULLING").upper())
    mode = _ascii_clean(status.get("mode") or "")
    port = status.get("port")
    detail = _ascii_clean(status.get("detail") or "")
    subproject = _ascii_clean(status.get("subproject") or "")
    old_sha = _ascii_clean(status.get("old_sha") or "")
    new_sha = _ascii_clean(status.get("new_sha") or "")
    patch_notes = _ascii_clean(status.get("patch_notes") or "")
    error = _ascii_clean(status.get("error") or "")

    try:
        pct = max(0, min(100, int(status.get("progress_pct") or 0)))
    except (TypeError, ValueError):
        pct = 0

    ts_now = time.time() if now is None else float(now)
    try:
        started_at = float(status.get("started_at") or ts_now)
    except (TypeError, ValueError):
        started_at = ts_now
    try:
        ref_end = float(status.get("updated_at") or ts_now) if not status.get("active") else ts_now
    except (TypeError, ValueError):
        ref_end = ts_now
    elapsed = _format_elapsed(max(0.0, ref_end - started_at))

    # 1. Header
    target = " ".join(part for part in (mode, f":{port}" if port else "") if part)
    head = f"NOTENSORSTRATA UPDATE  [{state}]" + (f"  {target}" if target else "")
    lines: list[str] = [_truncate(head, w)]

    # 2. Pure-ASCII pipeline stepper wrapped on arrow boundaries to fit width
    tokens = _step_tokens(status)
    sep = " -> "
    cur_line = ""
    for tok in tokens:
        cand = tok if not cur_line else f"{cur_line}{sep}{tok}"
        if len(cand) <= w:
            cur_line = cand
        else:
            if cur_line:
                lines.append(cur_line)
            cur_line = _truncate(f"-> {tok}" if tokens[0] != tok else tok, w)
    if cur_line:
        lines.append(cur_line)

    # 3. 20-char ASCII progress bar + elapsed time
    bar_len = 20
    filled = int(round(bar_len * pct / 100.0))
    bar = "[" + "#" * filled + "-" * (bar_len - filled) + "]"
    prog_line = f"{bar} {pct:>3d}%   elapsed {elapsed}"
    if len(prog_line) > w:
        prog_line = f"{bar} {pct:>3d}% {elapsed}"
    lines.append(_truncate(prog_line, w))

    # 4. Detail / active subproject
    if detail or subproject:
        if detail and subproject and subproject.lower() not in detail.lower():
            info = f"now: {detail} ({subproject})"
        elif detail:
            info = f"now: {detail}"
        else:
            info = f"now: {subproject}"
        lines.append(_truncate(info, w))

    # 5. Commit delta
    if old_sha or new_sha:
        if old_sha and new_sha and old_sha != new_sha:
            lines.append(_truncate(f"rev: {old_sha} -> {new_sha}", w))
        else:
            lines.append(_truncate(f"rev: {new_sha or old_sha}", w))

    # 6. Error (if failed)
    if error:
        lines.append(_truncate(f"err: {error}", w))

    # 7. Patch notes (optional)
    if patch_notes:
        lines.append(_truncate(f"notes: {patch_notes}", w))

    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m strata_control.update_status",
        description="Atomic live update status store and ASCII banner renderer",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_set = sub.add_parser("set", help="Write/update update-status.json atomically")
    p_set.add_argument("--state-dir", type=Path, default=None)
    p_set.add_argument("--state", required=True, choices=STATES)
    p_set.add_argument("--detail", default="")
    p_set.add_argument("--subproject", default="")
    p_set.add_argument("--progress", type=int, default=None)
    p_set.add_argument("--mode", default="")
    p_set.add_argument("--port", type=int, default=None)
    p_set.add_argument("--old-sha", default="")
    p_set.add_argument("--new-sha", default="")
    p_set.add_argument("--patch-notes", default="")
    p_set.add_argument("--pid", type=int, default=None)
    p_set.add_argument("--skipped", default=None, help="Comma-separated skipped stage names")
    p_set.add_argument("--error", default="")
    p_set.add_argument("--active", choices=("0", "1"), default=None)

    p_show = sub.add_parser("show", help="Show live update status")
    p_show.add_argument("--state-dir", type=Path, default=None)
    p_show.add_argument("--width", type=int, default=74)
    fmt = p_show.add_mutually_exclusive_group()
    fmt.add_argument("--ascii", action="store_true", help="Render ASCII banner (default)")
    fmt.add_argument("--json", action="store_true", help="Emit JSON")

    p_clear = sub.add_parser("clear", help="Remove update-status.json")
    p_clear.add_argument("--state-dir", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    sdir = (args.state_dir or default_state_dir()).expanduser()

    if args.cmd == "set":
        eff_active = None if args.active is None else (args.active == "1")
        write_status(
            sdir,
            state=args.state,
            detail=args.detail,
            subproject=args.subproject,
            progress_pct=args.progress,
            mode=args.mode,
            port=args.port,
            old_sha=args.old_sha,
            new_sha=args.new_sha,
            patch_notes=args.patch_notes,
            pid=args.pid,
            skipped_stages=args.skipped,
            error=args.error,
            active=eff_active,
        )
        return 0

    if args.cmd == "show":
        data = read_live_status(sdir)
        if not data:
            if args.json:
                print("null")
            return 1
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            print(render_ascii_banner(data, width=args.width))
        return 0

    if args.cmd == "clear":
        clear_status(sdir)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
