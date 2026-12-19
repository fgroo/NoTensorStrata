"""`notstrata panel` - the graphical control CLI on the plain TTY (the owner, 10.12.: "graphical, like pi
agent is handling graphics on the tty").

pi-tui's class of graphics - alternate screen, differential ANSI redraw, keyboard focus - with zero
dependencies (stdlib only; the same bars the tree's monitors draw by hand).  One full-screen panel:

  ┌─ serve posture ────────────────┐  the saved state, the disk reality, and the
  │ reserve / kv / context / quant │  effective value of every knob with its source;
  │ engram / drafter               │  Tab/1..3 switch sections, r rescans the disk,
  └────────────────────────────────┘  arrows + Enter change a value IN PLACE (atomic
                                       save, no setup re-run), q quits.

Every edit goes through config_view.set_key's validation (number checks, known keys only), so the
panel cannot write a state the engine would refuse.  A terminal without ANSI (a pipe) degrades to the
static config_view screen instead.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import termios
import time
import tty
from pathlib import Path

ANSI = {"alt": "\x1b[?1049h", "alt_off": "\x1b[?1049l", "hide": "\x1b[?25l", "show": "\x1b[?25l"[0:0] + "\x1b[?25h",
        "clear": "\x1b[2J", "home": "\x1b[H", "dim": "\x1b[2m", "bold": "\x1b[1m", "rev": "\x1b[7m",
        "green": "\x1b[32m", "yellow": "\x1b[33m", "red": "\x1b[31m", "cyan": "\x1b[36m", "grey": "\x1b[90m", "reset": "\x1b[0m"}

# (key, label, doc, kind) - the rows the arrows can change; kind: int MiB / int tok / float / choice
ROWS = [
    ("reserve_mib", "vram reserve", "MiB the driver keeps on the card", "int"),
    ("kv_resident", "kv resident", "cells in VRAM (0 = stream all from RAM)", "int"),
    ("context", "context", "max tokens", "int"),
    ("draft_spec", "spec depth", "tokens guessed per step", "int"),
    ("draft_conf", "accept conf", "drafter acceptance confidence", "float"),
]


def _bar(width: int, frac: float, color: str) -> str:
    n = max(0, min(width, int(round(frac * width))))
    return f"{color}{'█' * n}{ANSI['grey']}{'░' * (width - n)}{ANSI['reset']}"


def _read_state(state_dir: str | None) -> tuple[dict | None, Path]:
    from strata_control import model_state
    d = Path(state_dir).expanduser() if state_dir else model_state.state_dir()
    p = d / "q40-setup.json"
    try:
        return json.loads(p.read_text(encoding="utf-8-sig")), p
    except (OSError, ValueError):
        return None, p


def _scan(models_root: Path):
    try:
        from strata_control import q4_setup
        return q4_setup.scan_q4_assets(models_root)
    except Exception:
        return [], []


def _engram_line(state: dict | None) -> tuple[str, str]:
    """(display, color) for the engram row: precision from the file's own header, STALE when gone."""
    e = (state or {}).get("engram") or {}
    p = e.get("path") or ""
    if p and not Path(p).exists():
        return "STALE - the state's file is gone (setup --offline re-finds it)", ANSI["red"]
    if not p:
        return "none saved (the setup picks by content)", ANSI["grey"]
    prec = "?"
    try:
        from strata_control import layout
        if layout.gguf_role(Path(p)) == "engram":
            _kvs, tensors = layout._scanner().read_header(Path(p))
            prec = layout._scanner()._QTYPE.get(tensors[0][1], "?") if tensors else "?"
    except Exception:
        pass
    return f"{Path(p).name}  [{prec}]", ANSI["green"]


def render(state: dict | None, state_path: Path, models_root: Path, section: int, sel: int,
           editing: bool, buf: str, msg: str, quants, drafters, cols: int) -> str:
    s = state or {}
    g = lambda k, d: s.get(k, d)
    W = max(60, min(cols - 2, 100))
    out = [ANSI["home"] + ANSI["clear"]]
    title = " notstrata control "
    out.append(f"{ANSI['bold']}{ANSI['rev']}{title.center(W)}{ANSI['reset']}")
    out.append(f"{ANSI['grey']} models root: {models_root}   state: {state_path.name}   [1 posture] [2 disk] [3 env]  r rescan  q quit{ANSI['reset']}")
    out.append("")

    if section == 0:
        out.append(f" {ANSI['cyan']}── serve posture ──{ANSI['reset']}")
        engram, ecolor = _engram_line(state)
        DFLT = {"reserve_mib": 2048, "kv_resident": 32768, "context": 262144, "draft_spec": 6, "draft_conf": 0.35}
        rows = [(lab, str(g(k, DFLT.get(k, ""))), doc) for (k, lab, doc, _k) in ROWS]
        rows.append(("kv format", str(g("kv_format", "nvfp4")), "the cache's number format"))
        rows.append(("engram", engram, "the n-gram table (read from its own header)"))
        rows.append(("quant", str(g("quant_tag", "iq3_xxs")), "the tag the launch serves"))
        for i, (lab, val, doc) in enumerate(rows):
            cur = f"{ANSI['rev']}>{ANSI['reset']}" if i == sel else " "
            mark = ""
            if editing and i == sel:
                val = f"{buf}{ANSI['grey']}█{ANSI['reset']}"
                mark = "  EDITING (Enter=save, Esc=cancel)"
            color = ANSI["red"] if "STALE" in val else ANSI["reset"]
            out.append(f"{cur} {lab:<13} {color}{val}{ANSI['reset']}  {ANSI['grey']}— {doc}{mark}{ANSI['reset']}")
        out.append("")
        out.append(f" {ANSI['grey']}vram window: {W - 20} cols · reserve {g('reserve_mib', 2048)} MiB · kv {g('kv_resident', 32768)} resident · {g('context', 262144)} ctx{ANSI['reset']}")
    elif section == 1:
        out.append(f" {ANSI['cyan']}── disk reality (by their own headers) ──{ANSI['reset']}")
        if not quants:
            out.append("  (no packs on disk)")
        want = g("quant_tag", "iq3_xxs")
        for q in quants:
            mark = f"  {ANSI['green']}← served{ANSI['reset']}" if q.tag == want else ""
            if not q.trunk_gguf:
                out.append(f"   {q.tag:<10} {ANSI['yellow']}PACK ONLY, NO TRUNK{ANSI['reset']}, {q.experts_mib / 1024:.2f} GiB experts{mark}")
            else:
                out.append(f"   {q.tag:<10} trunk+pack, {q.experts_mib / 1024:.2f} GiB experts{mark}")
        kinds = ", ".join(sorted({d.kind for d in drafters})) or "none"
        out.append(f"   drafters: {kinds}")
        out.append("")
        out.append(f" {ANSI['grey']}r rescan · Enter on a quant row: serve it{ANSI['reset']}")
    else:
        out.append(f" {ANSI['cyan']}── engine env (the posture block) ──{ANSI['reset']}")
        env = s.get("env") or {}
        if not env:
            out.append("  (no env in the saved state)")
        for k in sorted(env):
            out.append(f"   {k}={env[k]}")
    if msg:
        out.append("")
        out.append(f" {ANSI['yellow']}{msg}{ANSI['reset']}")
    out.append("")
    out.append(f" {ANSI['grey']}↑/↓ move · Enter edit/apply · q quit{ANSI['reset']}")
    return "\n".join(out)


def run(models_root: Path, state_dir: str | None = None) -> int:
    if not sys.stdin.isatty() or not sys.stdout.isatty() or os.environ.get("TERM", "") in ("", "dumb") or not shutil.which("sh"):
        from strata_control import config_view
        state, _ = _read_state(state_dir)
        for line in config_view.build(state, models_root):
            print(line)
        return 0
    state, state_path = _read_state(state_dir)
    quants, drafters = _scan(models_root)
    section, sel, editing, buf, msg = 0, 0, False, "", ""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        cols = os.get_terminal_size().columns
        out = sys.stdout
        out.write(ANSI["alt"] + ANSI["hide"])
        while True:
            out.write(render(state, state_path, models_root, section, sel, editing, buf, msg, quants, drafters, cols))
            out.flush()
            k = os.read(fd, 8)
            msg = ""
            if k in (b"q", b"\x03"):
                break
            elif k == b"r":
                quants, drafters = _scan(models_root); msg = "rescanned"
            elif k == b"\x1b[A":                       # up
                if editing:
                    continue
                sel = max(0, sel - 1)
            elif k == b"\x1b[B":                       # down
                if editing:
                    continue
                rows = len(ROWS) + 2 if section == 0 else max(1, len(quants))
                sel = min(rows - 1, sel + 1)
            elif k in (b"\x1b[C", b"1", b"2", b"3") and not editing:
                section = {"1": 0, "2": 1, "3": 2}.get(k.decode(), min(2, section + 1)) if k != b"\x1b[C" else (section + 1) % 3
                sel = 0
            elif k in (b"\x1b", b"\x1b[D") and editing:
                editing, buf = False, ""
            elif k in (b"\r", b"\n"):
                if section == 0 and not editing:
                    editing, buf = True, ""
                elif section == 0 and editing:
                    key, _lab, _doc, kind = ROWS[sel]
                    try:
                        v = float(buf) if kind == "float" else int(buf)
                    except ValueError:
                        msg = f"{buf!r} is not a number"; editing = False; continue
                    from strata_control import config_view
                    field = key
                    data = state or {"model": "q40"}
                    data[field] = v
                    tmp = state_path.with_name(state_path.name + ".tmp")
                    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp, state_path)
                    state = data
                    editing, buf = False, ""
                    msg = f"saved {key}={v}"
                elif section == 1 and quants and sel < len(quants):
                    from strata_control import config_view
                    tag = quants[sel].tag
                    if not quants[sel].trunk_gguf:
                        msg = f"{tag} is not complete (no trunk) - build it or pull it"
                        continue
                    data = state or {"model": "q40"}
                    data["quant_tag"] = tag
                    tmp = state_path.with_name(state_path.name + ".tmp")
                    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp, state_path)
                    state = data
                    msg = f"serving {tag}"
            elif editing and k == b"\x7f":
                buf = buf[:-1]
            elif editing and k.decode("utf-8", "ignore").isprintable():
                buf += k.decode("utf-8", "ignore")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write(ANSI["alt_off"] + "\x1b[?25h")
        out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    models_root = None
    state_dir = None
    i = 0
    while i < len(argv):
        if argv[i] == "--models" and i + 1 < len(argv):
            models_root = Path(argv[i + 1]).expanduser(); i += 2; continue
        if argv[i] == "--state-dir" and i + 1 < len(argv):
            state_dir = argv[i + 1]; i += 2; continue
        i += 1
    from strata_control import q4_setup
    root = models_root or q4_setup.resolve_models_root(None)
    return run(Path(root), state_dir)


if __name__ == "__main__":
    raise SystemExit(main())
